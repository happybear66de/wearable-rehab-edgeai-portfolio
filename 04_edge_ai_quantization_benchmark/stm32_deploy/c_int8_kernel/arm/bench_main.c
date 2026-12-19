/* Bare-metal Cortex-M7 entrypoint invoking edge_ai_benchmark_run() from stm32h723_bench_harness.c */

extern void edge_ai_benchmark_run(void);

int main(void) {
  edge_ai_benchmark_run();
  return 0;
}
