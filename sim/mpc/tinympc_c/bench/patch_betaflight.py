"""Add the `mpcbench` CLI command and the TinyMPC sources to a Betaflight tree."""
import sys

root = sys.argv[1]
p = f"{root}/src/main/cli/cli.c"
s = open(p).read()
s = s.replace('#include "cli/settings.h"\n', '#include "cli/settings.h"\n#include "mpc/mpc_bench.h"\n', 1)
handler = '''
static void cliMpcBench(const char *cmdName, char *cmdline)
{
    UNUSED(cmdName);
    UNUSED(cmdline);
    for (int rep = 0; rep < 3; rep++) {
        mpcBenchResult_t r;
        mpcBenchRun(&r);
        const uint32_t mhz = r.coreHz / 1000000;
        cliPrintLinef("mpcbench nx=%u nu=%u N=%u max_iter=%u core=%uMHz solves=%u",
                      r.nx, r.nu, r.nh, r.maxIter, mhz, r.n);
        cliPrintLinef("  cycles/solve min %u mean %u max %u  (us: %u / %u / %u)",
                      r.cycMin, r.cycMean, r.cycMax, r.cycMin / mhz, r.cycMean / mhz, r.cycMax / mhz);
        cliPrintLinef("  fit: %u fixed + %u per iteration (%u us/iter); iters mean %u.%02u max %u",
                      r.cycFixed, r.cycPerIter, r.cycPerIter / mhz, r.itMean100 / 100, r.itMean100 % 100, r.itMax);
        cliPrintLinef("  vs python: max |du| %u e-6 (scaled), iteration count differs on %u", r.uErrMicro, r.itMismatch);
    }
}
'''
anchor = "static void cliVersion(const char *cmdName, char *cmdline)"
assert anchor in s
s = s.replace(anchor, handler + "\n" + anchor, 1)
entry = '    CLI_COMMAND_DEF("motor",  "get/set motor", "<index> [<value>]", cliMotor),\n'
assert entry in s
s = s.replace(entry, entry + '    CLI_COMMAND_DEF("mpcbench", "time the TinyMPC solver", NULL, cliMpcBench),\n', 1)
open(p, "w").write(s)
p = f"{root}/mk/source.mk"
s = open(p).read()
a = "            cli/cli.c \\\n            cli/settings.c \\\n            drivers/dshot.c"
assert a in s
s = s.replace(a, "            cli/cli.c \\\n            cli/settings.c \\\n            mpc/tiny.c \\\n            mpc/tiny_data.c \\\n            mpc/mpc_bench.c \\\n            drivers/dshot.c", 1)
open(p, "w").write(s)
