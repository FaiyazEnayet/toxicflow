# Security Policy

Toxicflow is a research codebase for recording exchange order flow,
reconstructing market state, and measuring liquidity signals. Security
reports are welcome and taken seriously.

## Supported versions

| Version | Supported |
| :--- | :--- |
| 1.5.x (latest release) | Yes |
| Earlier releases | No |

Fixes land on the latest release line. If you are on an older version,
please upgrade before reporting, since the issue may already be fixed.

## Reporting a vulnerability

Please report vulnerabilities privately through GitHub, not in a public
issue.

1. Go to the repository's **Security** tab:
   https://github.com/FaiyazEnayet/toxicflow/security
2. Use the private vulnerability reporting option there to open a draft
   security advisory describing the issue.

If the private reporting option is not available to you, open a regular
issue that asks for a private channel, without including exploit details,
proof-of-concept code, or sensitive data in the issue itself.

A helpful report includes:

- The affected version or commit.
- What the issue is and what an attacker could do with it.
- Steps to reproduce, ideally with the smallest example that shows it.
- Any suggested fix, if you have one.

## What to expect

This is a small research project maintained by one person, so response
times are best effort rather than guaranteed. Reports are read, confirmed
issues are fixed on the latest release line, and credit is given in the
advisory unless you ask otherwise. Please give a reasonable window to
ship a fix before disclosing publicly.

## Scope

In scope:

- Code in this repository, including the recorder, the analysis and
  export commands, example runners, and the dashboard build.

Out of scope:

- Third-party dependencies, which should be reported to their own
  projects. A heads-up here is still welcome if toxicflow pins or uses a
  dependency in a way that makes an upstream issue exploitable.
- Research data. Raw market recordings are not redistributed in this
  repository, so data availability questions are not security reports.
- The GitHub platform itself, including Actions runners and Pages
  hosting.
