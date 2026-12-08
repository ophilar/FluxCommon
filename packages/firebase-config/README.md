# Firebase client identity

Checks the six Firebase settings required by the shared client identity contract. Returns the invalid field names without exposing values or imposing an application error type. Optional placeholder detection is caller-owned and receives the original value. The function does not mutate, trim, substitute, or freeze the supplied configuration.

Firebase SDK initialization, emulator and named-database selection, auth lifecycle, credentials, and app-specific errors stay with their consumers. No runtime dependency. Run `npm test`.
