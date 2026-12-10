"""Exact greedy speculation: real graph with controlled transition weights.

The tiny control fixtures make the predictor perfect, wrong, or a false stop;
no production proposal override is used. Additional seeded weights exercise
nontrivial recurrence/PLE/cache state. Tests run under the common GPU lock.
"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
GGUF=ROOT/'build/qwen4-mtp/cli.gguf'
# R4: fixed depths 1..3 (chained drafts) and the cost-model policy must all emit
# exactly the ordinary greedy tokens and logits rows.
DRAFTS=('1','2','3','auto')


def control(path, predictor):
    shutil.copyfile(GGUF,path)
    manifest=json.loads(GGUF.with_suffix('.json').read_text())
    def q8(a):
        a=np.asarray(a,dtype=np.int8).reshape(-1,32)
        d=np.ones((len(a),1),dtype='<f2').view(np.uint8)
        return np.concatenate((d,a.view(np.uint8)),axis=1).tobytes()
    # Each embedding is a coordinate vector; the LM head maps it to the next
    # token in 1 -> 2 -> 3 -> 4 -> 5 -> stop(258). All residual blocks are zero.
    emb=np.zeros((512,256),dtype='<f4')
    for i in range(1,6): emb[i,i-1]=1
    emb[0,10]=1
    head=np.zeros((512,256),dtype=np.int8)
    for i in range(1,6): head[i+1 if i<5 else 258,i-1]=1
    # False-stop predictor shifts any embedding into the terminal coordinate.
    eh=np.zeros((256,512),dtype=np.int8)
    if predictor=='perfect': eh[:,:256]=np.eye(256,dtype=np.int8)
    if predictor=='stop': eh[4,:256]=1
    with path.open('r+b') as f:
        for item in manifest['tensors']:
            name=item['name']; blob=bytes(item['size_bytes'])
            if 'norm' in name and item['format']=='F32': blob=np.ones(np.prod(item['shape']),dtype='<f4').tobytes()
            if name=='token_embd.weight': blob=(emb.view('<u4')>>16).astype('<u2').tobytes()
            if name=='output.weight': blob=q8(head)
            if name.endswith('nextn.eh_proj.weight'): blob=q8(eh)
            assert len(blob)==item['size_bytes'],name
            f.seek(item['file_offset']); f.write(blob)


class Speculative(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(dir=ROOT/'build/qwen4-mtp'); self.path=Path(self.tmp.name); self.serial=0
    def tearDown(self): self.tmp.cleanup()
    def run_cli(self,gguf,mtp=True,tokens=(1,),n=8,chunk=3,context=32,extra=(),draft='1',env=None,logits_file=True):
        self.serial+=1; out=self.path/f'run{self.serial}.jsonl'; logits=self.path/f'run{self.serial}.f32'
        cmd=[str(ROOT/'pf'),'--qwen4',str(gguf),'--tokens',','.join(map(str,tokens)),
             '--max-new',str(n),'--chunk',str(chunk),'--context',str(context),'--runs-jsonl',str(out),
             *(['--logits',str(logits)] if logits_file else []),*(['--mtp-draft',draft] if mtp else []),*extra]
        p=subprocess.run(cmd,cwd=ROOT,capture_output=True,timeout=45,env={**os.environ,**(env or {})})
        self.assertEqual(p.returncode,0,p.stderr.decode(errors='replace'))
        records=[json.loads(s) for s in out.read_text().splitlines()]
        return records,np.fromfile(logits,'<f4') if logits_file else None
    def test_greedy_ids_from_the_gpu(self):
        """Decode VIII: without --logits, greedy drafts and verifies read back GPU argmax ids only;
        the tokens equal the ordinary run, with the GPU argmax and with the CPU scan (`argmax`)."""
        for predictor in ('perfect','wrong','stop'):
            gguf=self.path/f'{predictor}.gguf'; control(gguf,predictor)
            ordinary,_=self.run_cli(gguf,False,logits_file=False)
            for draft in DRAFTS:
                for env in ({},{'QW4_REF_KERNELS':'argmax'}):
                    with self.subTest(predictor=predictor,draft=draft,env=env):
                        rows,_=self.run_cli(gguf,draft=draft,env=env,logits_file=False)
                        self.assertEqual(rows[0]['generated_ids'],ordinary[0]['generated_ids'])
                        self.assertGreater(rows[0]['mtp']['proposed'],0)
        seeded,_=self.run_cli(GGUF,False,tokens=(12,45,19,71,83),n=12,logits_file=False)
        for draft in DRAFTS:
            with self.subTest(seeded=draft):
                rows,_=self.run_cli(GGUF,tokens=(12,45,19,71,83),n=12,draft=draft,logits_file=False)
                self.assertEqual(rows[0]['generated_ids'],seeded[0]['generated_ids'])
    def test_draft_head_prefix(self):
        """Decode VIII: drafts scored on the first PICOFORGE_MTP_VOCAB rows of the LM head. Rows 0..3
        hold none of the chain's next tokens 4, 5, 258: every draft that needs one is wrong, and the
        output stays the ordinary greedy run; 300 rows hold them all and the perfect predictor keeps
        every draft."""
        gguf=self.path/'perfect.gguf'; control(gguf,'perfect')
        ordinary,ref=self.run_cli(gguf,False)
        for rows_scored,all_kept in (('4',False),('300',True)):
            with self.subTest(rows=rows_scored):
                rows,actual=self.run_cli(gguf,env={'PICOFORGE_MTP_VOCAB':rows_scored})
                self.assertEqual(rows[0]['generated_ids'],ordinary[0]['generated_ids'])
                np.testing.assert_array_equal(actual.view('<u4'),ref.view('<u4'))
                metric=rows[0]['mtp']; self.assertGreater(metric['proposed'],0)
                self.assertEqual(metric['accepted']==metric['proposed'],all_kept)
    def test_accept_reject_false_stop_and_verified_stop(self):
        for predictor in ('perfect','wrong','stop'):
          gguf=self.path/f'{predictor}.gguf'; control(gguf,predictor)
          ordinary,ref=self.run_cli(gguf,False)
          for draft in DRAFTS:
            with self.subTest(predictor=predictor,draft=draft):
                rows,actual=self.run_cli(gguf,draft=draft)
                self.assertEqual(rows[0]['generated_ids'],[2,3,4,5,258])
                self.assertEqual(rows[0]['generated_ids'],ordinary[0]['generated_ids'])
                np.testing.assert_array_equal(actual.view('<u4'),ref.view('<u4'))
                metric=rows[0]['mtp']; self.assertGreater(metric['proposed'],0)
                self.assertEqual(rows[0]['stop_reason'],'stop')
                # proposed_at counts a draft only when all drafts before it were accepted
                self.assertLessEqual(sum(metric['proposed_at']),metric['proposed'])
                self.assertEqual(sum(metric['accepted_at']),metric['accepted'])
                if predictor=='perfect':
                    self.assertEqual(metric['accepted'],metric['proposed']); self.assertEqual(metric['rollback_count'],0)
                if draft!='1': continue
                if predictor=='perfect':
                    self.assertEqual(metric['accepted'],metric['proposed']); self.assertEqual(metric['rollback_count'],0)
                elif predictor=='wrong':
                    self.assertEqual(metric['accepted'],0); self.assertEqual(metric['rollback_count'],metric['proposed'])
                else:
                    self.assertEqual(metric['rollback_count'],0); self.assertEqual(metric['accepted'],1)
                    self.assertGreater(metric['proposed'],1)
    def test_first_stop_budgets_chunk_one_and_cancellation(self):
        gguf=self.path/'perfect.gguf'; control(gguf,'perfect')
        first,_=self.run_cli(gguf,tokens=(5,)); self.assertEqual(first[0]['generated_ids'],[258]); self.assertEqual(first[0]['mtp']['proposed'],0)
        for n in (0,1,2,3,4,5):
            for stop in (0,1,2,3,7):
                kw=dict(n=n,chunk=1,context=1+max(n,1),extra=('--stop-after',str(stop)))
                ref,_=self.run_cli(gguf,False,**kw)
                for draft in DRAFTS:
                  with self.subTest(n=n,stop=stop,draft=draft):
                    rows,_=self.run_cli(gguf,draft=draft,**kw)
                    self.assertEqual(rows[0]['generated_ids'],ref[0]['generated_ids'])
                    self.assertEqual(rows[0]['stop_reason'],ref[0]['stop_reason'])
                    self.assertLessEqual(rows[0]['prompt_tokens']+rows[0]['generated_tokens'],rows[0]['context'])
    def test_stop_at_each_verified_position(self):
        for predictor in ('perfect','wrong','stop'):
            gguf=self.path/f'{predictor}.gguf'; control(gguf,predictor)
            for first in (2,3,4,5):
              for draft in DRAFTS:
                with self.subTest(predictor=predictor,first=first,draft=draft):
                    rows,_=self.run_cli(gguf,tokens=(first,),draft=draft)
                    self.assertEqual(rows[0]['generated_ids'],[*range(first+1,6),258])
                    self.assertEqual(rows[0]['stop_reason'],'stop')
                    # The terminal token is never fed back into trunk history.
                    self.assertEqual(rows[0]['position'],rows[0]['generated_tokens'])
    def test_seeded_state_rejection_and_replay(self):
        reference,_=self.run_cli(GGUF,False,tokens=(12,45,19,71,83),n=12,chunk=3)
        for draft in DRAFTS:
            with self.subTest(draft=draft):
                rows,_=self.run_cli(GGUF,tokens=(12,45,19,71,83),n=12,chunk=3,extra=('--repeat','2','--replay-chunk','1'),draft=draft)
                for row in rows: self.assertEqual(row['generated_ids'],reference[0]['generated_ids'])
                if draft!='auto': self.assertGreater(rows[0]['mtp']['rollback_count'],0)

if __name__=='__main__':unittest.main()
