#!/usr/bin/env python3
"""Offline CPU-stub regression tests for tools/cuda_large_vram_parity.c."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "tools" / "cuda_large_vram_parity.c"

STUB_C = r"""
#define _GNU_SOURCE
#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef int CUresult;
typedef int CUdevice;
typedef void *CUcontext;
typedef void *CUmodule;
typedef void *CUfunction;
typedef void *CUstream;
typedef void *CUgraph;
typedef void *CUgraphNode;
typedef void *CUgraphExec;
typedef uint64_t CUdeviceptr;
typedef void *cublasHandle_t;
typedef int cufftHandle;

typedef struct {
    CUfunction func;
    unsigned int gridDimX, gridDimY, gridDimZ;
    unsigned int blockDimX, blockDimY, blockDimZ;
    unsigned int sharedMemBytes;
    void **kernelParams;
    void **extra;
} CUDA_KERNEL_NODE_PARAMS_LOCAL;

typedef struct {
    size_t srcXInBytes, srcY, srcZ, srcLOD;
    int srcMemoryType;
    const void *srcHost;
    CUdeviceptr srcDevice;
    void *srcArray;
    void *reserved0;
    size_t srcPitch, srcHeight;
    size_t dstXInBytes, dstY, dstZ, dstLOD;
    int dstMemoryType;
    void *dstHost;
    CUdeviceptr dstDevice;
    void *dstArray;
    void *reserved1;
    size_t dstPitch, dstHeight;
    size_t WidthInBytes, Height, Depth;
} CUDA_MEMCPY3D_LOCAL;

extern void *__real_dlopen(const char *path, int flags);
void *__wrap_dlopen(const char *path, int flags) {
    if (path && (strstr(path, "libcuda") || strstr(path, "libcublas") || strstr(path, "libcufft"))) {
        return __real_dlopen(NULL, RTLD_NOW);
    }
    return __real_dlopen(path, flags);
}

static int env_int(const char *name) {
    const char *v = getenv(name);
    return (v && *v) ? atoi(v) : 0;
}

static int g_mem_allocs = 0, g_mem_frees = 0;
static int g_cublas_destroys = 0, g_cufft_destroys = 0;
static int g_stream_destroys = 0, g_graph_destroys = 0, g_gexec_destroys = 0;
static int g_mod_unloads = 0, g_ctx_destroys = 0;

typedef struct {
    int is_memcpy;
    CUdeviceptr src;
    CUdeviceptr dst;
    uint32_t count;
    uint32_t step;
    size_t bytes;
} GraphOp;

#define MAX_GRAPH_OPS 1024
static GraphOp g_ops[MAX_GRAPH_OPS];
static int g_n_ops = 0;

static float f16_to_f32_simple(uint16_t h) {
    switch (h) {
    case 0x3400u: return  0.25f;
    case 0x3800u: return  0.50f;
    case 0x3A00u: return  0.75f;
    case 0x3C00u: return  1.00f;
    case 0xB400u: return -0.25f;
    case 0xB800u: return -0.50f;
    case 0xBA00u: return -0.75f;
    default:      return  0.00f;
    }
}

CUresult cuInit(unsigned int flags) { (void)flags; return 0; }
CUresult cuDeviceGet(CUdevice *d, int ord) { *d = ord; return 0; }
CUresult cuDeviceGetAttribute(int *val, int attr, CUdevice dev) {
    (void)dev;
    if (attr == 75) { *val = 7; return 0; }
    if (attr == 76) { *val = 0; return 0; }
    *val = 1;
    return 0;
}
CUresult cuCtxCreate_v2(CUcontext *ctx, unsigned int flags, CUdevice dev) {
    (void)flags; (void)dev;
    *ctx = (CUcontext)(uintptr_t)0x100;
    return 0;
}
CUresult cuCtxDestroy_v2(CUcontext ctx) {
    (void)ctx;
    g_ctx_destroys++;
    return env_int("FAIL_CTX_DESTROY");
}
CUresult cuCtxSetCurrent(CUcontext ctx) { (void)ctx; return 0; }
CUresult cuCtxSynchronize(void) { return 0; }
CUresult cuMemGetInfo_v2(size_t *free_b, size_t *total_b) {
    /* Report 2 GiB free so Test 1 takes the vram_4g_skipped path offline without 4.5 GiB RAM. */
    *free_b = 2ULL * 1024ULL * 1024ULL * 1024ULL;
    *total_b = 4ULL * 1024ULL * 1024ULL * 1024ULL;
    return 0;
}
CUresult cuMemAlloc_v2(CUdeviceptr *dptr, size_t bytes) {
    void *p = calloc(1, bytes ? bytes : 1);
    if (!p) return 2;
    g_mem_allocs++;
    *dptr = (CUdeviceptr)(uintptr_t)p;
    return 0;
}
CUresult cuMemFree_v2(CUdeviceptr dptr) {
    g_mem_frees++;
    free((void *)(uintptr_t)dptr);
    int fail = env_int("FAIL_MEM_FREE");
    if (fail && g_mem_frees == 2) return fail;
    return 0;
}
CUresult cuMemsetD32_v2(CUdeviceptr dst, unsigned int val, size_t count) {
    uint32_t *p = (uint32_t *)(uintptr_t)dst;
    for (size_t i = 0; i < count; i++) p[i] = val;
    return 0;
}
CUresult cuMemcpyHtoD_v2(CUdeviceptr dst, const void *src, size_t bytes) {
    memcpy((void *)(uintptr_t)dst, src, bytes);
    return 0;
}
CUresult cuMemcpyDtoH_v2(void *dst, CUdeviceptr src, size_t bytes) {
    memcpy(dst, (const void *)(uintptr_t)src, bytes);
    return 0;
}
CUresult cuMemcpyDtoD_v2(CUdeviceptr dst, CUdeviceptr src, size_t bytes) {
    memcpy((void *)(uintptr_t)dst, (const void *)(uintptr_t)src, bytes);
    return 0;
}
CUresult cuModuleLoadData(CUmodule *mod, const void *img) {
    (void)img;
    *mod = (CUmodule)(uintptr_t)0x200;
    return 0;
}
CUresult cuModuleUnload(CUmodule mod) {
    (void)mod;
    g_mod_unloads++;
    return env_int("FAIL_MOD_UNLOAD");
}
CUresult cuModuleGetFunction(CUfunction *fn, CUmodule mod, const char *name) {
    (void)mod;
    if (strcmp(name, "fill_vram_u32") == 0) *fn = (CUfunction)(uintptr_t)0x301;
    else if (strcmp(name, "graph_lcg_step") == 0) *fn = (CUfunction)(uintptr_t)0x302;
    else return 500;
    return 0;
}
CUresult cuLaunchKernel(CUfunction f, unsigned int gx, unsigned int gy, unsigned int gz,
                        unsigned int bx, unsigned int by, unsigned int bz,
                        unsigned int shared, CUstream s, void **params, void **extra) {
    (void)f; (void)gx; (void)gy; (void)gz; (void)bx; (void)by; (void)bz;
    (void)shared; (void)s; (void)params; (void)extra;
    return 0;
}
CUresult cuStreamCreate(CUstream *s, unsigned int flags) {
    (void)flags;
    *s = (CUstream)(uintptr_t)0x400;
    return 0;
}
CUresult cuStreamSynchronize(CUstream s) { (void)s; return 0; }
CUresult cuStreamDestroy_v2(CUstream s) {
    (void)s;
    g_stream_destroys++;
    return env_int("FAIL_STREAM_DESTROY");
}
CUresult cuGraphCreate(CUgraph *g, unsigned int flags) {
    (void)flags;
    g_n_ops = 0;
    *g = (CUgraph)(uintptr_t)0x500;
    return 0;
}
CUresult cuGraphAddKernelNode(CUgraphNode *node, CUgraph g, const CUgraphNode *deps,
                              size_t ndeps, const CUDA_KERNEL_NODE_PARAMS_LOCAL *params) {
    (void)g; (void)deps; (void)ndeps;
    if (g_n_ops >= MAX_GRAPH_OPS) return 2;
    GraphOp *op = &g_ops[g_n_ops++];
    op->is_memcpy = 0;
    op->src = *(CUdeviceptr *)params->kernelParams[0];
    op->dst = *(CUdeviceptr *)params->kernelParams[1];
    op->count = *(uint32_t *)params->kernelParams[2];
    op->step = *(uint32_t *)params->kernelParams[3];
    *node = (CUgraphNode)(uintptr_t)(0x1000 + g_n_ops);
    return 0;
}
CUresult cuGraphAddMemcpyNode(CUgraphNode *node, CUgraph g, const CUgraphNode *deps,
                              size_t ndeps, const CUDA_MEMCPY3D_LOCAL *mc, CUcontext ctx) {
    (void)g; (void)deps; (void)ndeps; (void)ctx;
    if (g_n_ops >= MAX_GRAPH_OPS) return 2;
    GraphOp *op = &g_ops[g_n_ops++];
    op->is_memcpy = 1;
    op->src = mc->srcDevice;
    op->dst = mc->dstDevice;
    op->bytes = mc->WidthInBytes;
    *node = (CUgraphNode)(uintptr_t)(0x1000 + g_n_ops);
    return 0;
}
CUresult cuGraphInstantiateWithFlags(CUgraphExec *ge, CUgraph g, unsigned long long flags) {
    (void)g; (void)flags;
    *ge = (CUgraphExec)(uintptr_t)0x600;
    return 0;
}
CUresult cuGraphLaunch(CUgraphExec ge, CUstream s) {
    (void)ge; (void)s;
    for (int i = 0; i < g_n_ops; i++) {
        GraphOp *op = &g_ops[i];
        if (op->is_memcpy) {
            memcpy((void *)(uintptr_t)op->dst, (const void *)(uintptr_t)op->src, op->bytes);
        } else {
            const uint32_t *src = (const uint32_t *)(uintptr_t)op->src;
            uint32_t *dst = (uint32_t *)(uintptr_t)op->dst;
            for (uint32_t j = 0; j < op->count; j++) {
                dst[j] = (src[j] * 1664525u + 1013904223u) ^ op->step;
            }
        }
    }
    return 0;
}
CUresult cuGraphExecDestroy(CUgraphExec ge) {
    (void)ge;
    g_gexec_destroys++;
    return env_int("FAIL_GEXEC_DESTROY");
}
CUresult cuGraphDestroy(CUgraph g) {
    (void)g;
    g_graph_destroys++;
    return env_int("FAIL_GRAPH_DESTROY");
}

int cublasCreate_v2(cublasHandle_t *h) { *h = (cublasHandle_t)(uintptr_t)0x700; return 0; }
int cublasDestroy_v2(cublasHandle_t h) {
    (void)h;
    g_cublas_destroys++;
    return env_int("FAIL_CUBLAS_DESTROY");
}
int cublasGemmEx(cublasHandle_t h, int ta, int tb, int m, int n, int k,
                 const void *alpha, const void *A, int Atype, int lda,
                 const void *B, int Btype, int ldb, const void *beta,
                 void *C, int Ctype, int ldc, int computeType, int algo) {
    (void)h; (void)ta; (void)tb; (void)n; (void)alpha; (void)Atype;
    (void)Btype; (void)beta; (void)Ctype; (void)computeType; (void)algo;
    const uint16_t *a = (const uint16_t *)A;
    const uint16_t *b = (const uint16_t *)B;
    float *c = (float *)C;
    const int coords[8][2] = {
        {0, 0}, {0, 2047}, {2047, 0}, {2047, 2047},
        {513, 1029}, {1024, 512}, {1777, 333}, {999, 1999}
    };
    for (int idx = 0; idx < 8; idx++) {
        int r = coords[idx][0], col = coords[idx][1];
        double acc = 0.0;
        for (int kk = 0; kk < k; kk++) {
            float va = f16_to_f32_simple(a[(size_t)kk * (size_t)lda + (size_t)r]);
            float vb = f16_to_f32_simple(b[(size_t)col * (size_t)ldb + (size_t)kk]);
            acc += (double)va * (double)vb;
        }
        c[(size_t)col * (size_t)ldc + (size_t)r] = (float)acc;
    }
    (void)m;
    return 0;
}

static size_t g_fft_n3 = 0;
int cufftPlan3d(cufftHandle *plan, int nx, int ny, int nz, int type) {
    (void)type;
    g_fft_n3 = (size_t)nx * (size_t)ny * (size_t)nz;
    *plan = 42;
    return 0;
}
int cufftExecC2C(cufftHandle plan, void *in, void *out, int dir) {
    (void)plan;
    float *src = (float *)in;
    float *dst = (float *)out;
    if (dir == 1 /* CUFFT_INVERSE */) {
        float scale = (float)g_fft_n3;
        for (size_t i = 0; i < g_fft_n3 * 2; i++) {
            dst[i] = src[i] * scale;
        }
        if (env_int("INJECT_FFT_NAN")) {
            dst[0] = NAN;
        }
    }
    return 0;
}
int cufftDestroy(cufftHandle plan) {
    (void)plan;
    g_cufft_destroys++;
    return env_int("FAIL_CUFFT_DESTROY");
}

__attribute__((destructor))
static void dump_counters(void) {
    fprintf(stderr,
            "STUB_COUNTERS mem_allocs=%d mem_frees=%d cublas=%d cufft=%d streams=%d graphs=%d gexecs=%d mods=%d ctxs=%d\n",
            g_mem_allocs, g_mem_frees, g_cublas_destroys, g_cufft_destroys,
            g_stream_destroys, g_graph_destroys, g_gexec_destroys,
            g_mod_unloads, g_ctx_destroys);
}
"""


def _build_probe(tmpdir: Path) -> Path:
    stub = tmpdir / "stub.c"
    exe = tmpdir / "cuda_large_vram_parity"
    stub.write_text(STUB_C, encoding="utf-8")
    cc = os.environ.get("CC", "cc")
    subprocess.run(
        [
            cc,
            "-O2",
            "-Wall",
            "-Wextra",
            "-Wshadow",
            "-Werror",
            "-rdynamic",
            "-Wl,--wrap=dlopen",
            "-I",
            str(ROOT / "tools"),
            str(SOURCE),
            str(stub),
            "-ldl",
            "-lm",
            "-o",
            str(exe),
        ],
        check=True,
        timeout=60,
    )
    return exe


@unittest.skipUnless(shutil.which("cc"), "needs a C compiler")
class CudaLargeVramParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory(prefix="nvdriver-large-vram-")
        cls.addClassCleanup(cls._tmpdir.cleanup)
        cls.exe = _build_probe(Path(cls._tmpdir.name))

    def _run_probe(self, extra_env=None):
        env = dict(os.environ)
        if extra_env:
            env.update(extra_env)
        res = subprocess.run(
            [str(self.exe)],
            capture_output=True,
            text=True,
            env=env,
            check=False,
            timeout=30,
        )
        return res, json.loads(res.stdout)

    def _assert_all_freed(self, stderr: str) -> None:
        for line in stderr.splitlines():
            if line.startswith("STUB_COUNTERS "):
                c = {k: int(v) for k, v in (item.split("=", 1) for item in line.split()[1:])}
                self.assertGreater(c["mem_allocs"], 0)
                self.assertEqual(c["mem_allocs"], c["mem_frees"], line)
                self.assertEqual(c["cublas"], 1, line)
                self.assertEqual(c["cufft"], 1, line)
                self.assertEqual(c["streams"], 1, line)
                self.assertEqual(c["graphs"], 1, line)
                self.assertEqual(c["gexecs"], 1, line)
                self.assertEqual(c["mods"], 1, line)
                self.assertEqual(c["ctxs"], 1, line)
                return
        self.fail(f"missing STUB_COUNTERS in stderr: {stderr!r}")

    def test_baseline_runs_gemm_cufft_graph512_and_skips_4g_on_small_vram(self) -> None:
        res, report = self._run_probe()
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertTrue(report["passed"])
        self.assertTrue(report["vram_4g_skipped"])
        self.assertTrue(report["gemm2048_ok"])
        self.assertTrue(report["cufft3d_ok"])
        self.assertTrue(report["graph512_ok"])
        self.assertEqual(report["rc_teardown"], 0)
        self._assert_all_freed(res.stderr)

    def test_cufft_nan_fails_cufft3d_ok_and_passed(self) -> None:
        res, report = self._run_probe({"INJECT_FFT_NAN": "1"})
        self.assertEqual(res.returncode, 1)
        self.assertFalse(report["passed"])
        self.assertFalse(report["cufft3d_ok"])
        self.assertEqual(report["rc_teardown"], 0)
        self._assert_all_freed(res.stderr)

    def test_teardown_failures_emit_json_gate_passed_and_finish_cleanup(self) -> None:
        for env_key in (
            "FAIL_CUBLAS_DESTROY",
            "FAIL_CUFFT_DESTROY",
            "FAIL_STREAM_DESTROY",
            "FAIL_GEXEC_DESTROY",
            "FAIL_GRAPH_DESTROY",
            "FAIL_MEM_FREE",
            "FAIL_MOD_UNLOAD",
            "FAIL_CTX_DESTROY",
        ):
            with self.subTest(env_key=env_key):
                res, report = self._run_probe({env_key: "700"})
                self.assertEqual(res.returncode, 1)
                self.assertFalse(report["passed"])
                self.assertEqual(report["rc_teardown"], 700)
                self._assert_all_freed(res.stderr)


if __name__ == "__main__":
    unittest.main()
