# Security Policy

## Reporting a vulnerability

Please report security issues privately to **info@nirry.net** rather than in a
public issue. Include a file that reproduces the problem. You'll get an
acknowledgement, and a fix or a clear explanation.

## Design notes

gguftok reads **untrusted files** (a GGUF may come from anywhere), so the parser
is defensive: it reads only the metadata block and never the tensor data, rejects
a bad magic or an unsupported version, bounds string and array lengths against
absurd values before allocating, and decodes text leniently. It never executes
anything from the file — it is a reader, not a loader.

## Supported versions

Fixes land on the latest release.
