// SPDX-License-Identifier: Apache-2.0
// GB10 driver for check.cpp: one gpuq gate job, 2 nominal repetitions of each mode, each in its own child process.
//   gb10-probe --owner <owner> --name cluster-dsmem-5x1x2-zpartner --max-minutes 5 probe.cu
// Prints "RUN <mode> <rep> exit=<status>", then the child's --capture records and stderr.
#define main zpartner_main
#include "check.cpp"
#undef main

#include <sys/wait.h>
#include <unistd.h>

int main() {
  const char* const modes[2][3] = {{"zpartner", "--capture", nullptr}, {"wrong-peer", "--capture", "--wrong-peer"}};
  int bad = 0;
  for (int m = 0; m < 2; ++m)
    for (int rep = 0; rep < 2; ++rep) {
      std::fflush(nullptr);
      const pid_t pid = fork();
      if (pid == 0) {
        char a0[] = "zpartner", a1[] = "--capture", a2[] = "--wrong-peer";
        char* args[] = {a0, a1, m ? a2 : nullptr, nullptr};
        dup2(1, 2);  // stderr after stdout, in order
        std::printf("RUN %s %d\n", modes[m][0], rep);
        const int rc = zpartner_main(m ? 3 : 2, args);
        std::fflush(nullptr);  // _Exit skips the stdio flush: without it the last records are lost
        std::_Exit(rc);
      }
      int status = 0;
      waitpid(pid, &status, 0);
      const int code = WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
      std::printf("EXIT %s %d %d\n", modes[m][0], rep, code);
      bad |= code != (m ? 1 : 0);
    }
  std::printf("result %s\n", bad ? "FAIL" : "PASS");
  return bad;
}
