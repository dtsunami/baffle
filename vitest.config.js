import { defineConfig } from 'vitest/config';

export default defineConfig({
  test: {
    // Full 30-file parallel runs contend on CPU-heavy Argon2id/X25519, DSSS audio DSP,
    // multi-server HTTP harnesses, and Python AST subprocesses on 2-vCPU CI runners.
    testTimeout: 20_000,
    hookTimeout: 20_000,
  },
});