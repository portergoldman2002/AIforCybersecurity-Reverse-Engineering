# Upstream Project Record

This directory records the source project from which the focused CS 440
function-boundary demonstration was adapted.

## Upstream Repository

```text
Repository: https://github.com/PSUCyberSecurityLab/AIforCybersecurity
Commit: d914f2ceaed33b482792ef040b91fc3f901f279e
Directory: Chapter2-DL-for-Reverse-Engineering/FunBoundary
```

`UPSTREAM_CHAPTER_README.md` preserves the Chapter 2 overview included with the
downloaded source snapshot.

The focused repository does not include the unrelated book chapters or the
separate `FunSignature`/EKLAVYA submodule. The runnable boundary implementation
does not import or otherwise depend on that submodule.

The original Chapter 2 implementation expected `.bb` corpus files under
`Data/x86_O1`, but that corpus was not distributed with the reviewed directory.
The focused project therefore supplies a clearly labeled generated dataset for
software verification and does not claim to reproduce research-scale metrics.
