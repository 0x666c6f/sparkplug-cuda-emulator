# Installed event creation flags

Configure with CUDA_EMULATOR_FIXTURES=ON, build, and run CTest with
-R '^installed_event_create_flags$'. The standalone C++17 consumer runs
on CPU against a relocated CMake package.

CUDA 13.5 GB10 gate 1085 captured the exact nominal and control transcripts.
Blocking synchronization combined with disabled timing produces a usable
event. An elapsed-time query returns 400 and preserves the output. IPC
creation without disabled timing returns 1 and preserves the existing event
and guard bytes. The control substitutes valid flags at the refusal site and
must fail its status assertion. The fixture does not time host blocking.
