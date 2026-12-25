# aclpubcheck run against the review-mode PDF

Output of `aclpubcheck --paper_type long` executed on `submission/paper/main.pdf`
compiled in `[review]` mode.

The `Error.MARGIN` entries here are the documented false positive: aclpubcheck is
designed for camera-ready PDFs, and review-mode line numbers in the outer margins
are reported as text bleeding into the margin (see the aclpubcheck README).

To check formatting, compile a copy in final mode (`\usepackage{acl}`) and run
aclpubcheck on that; the review-mode PDF in `submission/paper/` is the one that
gets submitted. The final-mode check passes clean.
