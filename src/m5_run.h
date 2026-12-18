/* pf for Mistral 5 models: one answer (--chat TEXT) or the terminal chat. pf.c calls it when the
 * chosen GGUF's architecture is nemochonk; argv as for qw4_cli (argv[2] = the GGUF path). */
#ifndef PICOFORGE_M5_RUN_H
#define PICOFORGE_M5_RUN_H

int m5_cli(int argc, char **argv);

#endif
