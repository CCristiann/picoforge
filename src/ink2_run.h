/* pf for Inkling 2 models: one answer (--chat TEXT) or the terminal chat. pf.c calls it when the
 * chosen GGUF's architecture is inkling2_loop; argv as for qw4_cli (argv[2] = the GGUF path). */
#ifndef PICOFORGE_INK2_RUN_H
#define PICOFORGE_INK2_RUN_H

int ink2_cli(int argc, char **argv);

#endif
