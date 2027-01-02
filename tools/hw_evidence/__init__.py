"""Signed, challenge-bound hardware validation evidence harness and verifier for cuda-emulator."""

SCHEMA_VERSION = "cuda-emulator-hw-evidence/2"
SIGNING_NAMESPACE = "cuda-emulator-hw-evidence/2"
CHALLENGE_DOMAIN = "cuda-emulator-hw-challenge/2"
MAINTAINER_LOGIN = "0x666c6f"
MAINTAINER_USER_ID = 4120347
TRUSTED_MAINTAINERS = frozenset({"0x666c6f"})
TRUSTED_MAINTAINER_IDS = {4120347: "0x666c6f"}

EXIT_OK = 0
EXIT_INVALID = 1
EXIT_DISAGREES = 10
