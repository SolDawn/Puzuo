# Security policy

Report a security issue privately through **Security → Advisories → Report a vulnerability** if that option is available on the repository. Otherwise, contact the repository maintainer privately using a contact method listed on their profile. Keep security reports and any sensitive samples out of public issues.

Include the Puzuo version or commit, affected command, dependency versions, observed impact, and the smallest example the maintainers can use to investigate. Remove credentials, proprietary inputs, and personal data from logs and attachments.

Backbone, readout, and head extensions are installed Python code. Install extensions from sources you trust. Review the upstream source and terms when obtaining checkpoints or datasets for a reproduction.

PyTorch distributed training checkpoints use Python-serialized metadata. Open FSDP run directories only from trusted sources. Share the standalone model produced by `puzuo export` for inference. Inference rejects Python embedded in an export by default. Enable `--trust-export-code` only for an export from a source you trust. File hashes check integrity against the manifest supplied with the export.
