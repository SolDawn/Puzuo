# Security policy · 安全说明

## Report an issue privately · 私下报告安全问题

Report a security issue privately through **Security → Advisories → Report a vulnerability** if that option is available on the repository. If private reporting is unavailable, open a public issue requesting a private channel without disclosing the problem. Keep security reports and any sensitive samples out of public issues.

Include the Puzuo version or commit, affected command, dependency versions, observed impact, and the smallest example the maintainers can use to investigate. Remove credentials, proprietary inputs, and personal data from logs and attachments.

请通过仓库的 **Security → Advisories → Report a vulnerability** 私下反馈。如入口暂未开启，请仅在 Issue 中请求私下联系。请勿公开问题细节、复现数据、日志或密钥。

## Components and checkpoints · 组件与检查点

Python components can execute code from project files, installed distributions, saved runs or explicitly trusted exports. Static listing reads declarations. Recipe resolution, checks, training, analysis and evaluation can instantiate components. Install extensions from sources you trust. Review the upstream source and terms when obtaining checkpoints or datasets for a reproduction.

PyTorch distributed training checkpoints use Python-serialized metadata. Open FSDP run directories only from trusted sources. Share the standalone model produced by `puzuo export` for inference. Inference rejects Python embedded in an export by default. Enable `--trust-export-code` only for an export from a source you trust. File hashes check integrity against the manifest supplied with the export.

组件和训练检查点可能包含可执行代码。请仅使用来自可信来源的项目与训练目录。对外分发推理模型时优先使用 `puzuo export` 生成的独立目录。

## Dashboard trust boundary · 工作台访问

Run the dashboard under an account limited to a trusted project. Its default loopback URL allows local clients to edit files and launch jobs. Set a high-entropy `PUZUO_DASHBOARD_TOKEN` on shared machines. On a trusted LAN, `--lan` generates a fresh token unless one is configured. Keep the startup terminal private. LAN traffic uses plain HTTP. For remote use, keep the service private behind a TLS proxy or an SSH tunnel. Forward the original Host and disable buffering for the event stream. Use a separate `PUZUO_DASHBOARD_VIEW_TOKEN` for observers or start with `--read-only`. Observers can read project logs, paths, recipes, predictions, checkpoints and exports. Treat that access as sensitive. Operators can execute trusted project Python through training and evaluation.

Avoid committing `.puzuo/`, `outputs/`, tokens, or private requests. Dashboard job logs and prediction inputs remain under `.puzuo/jobs/` until removed by the project owner. Rotate tokens by restarting the service. On Linux a restarted dashboard can reconnect to workers with matching process identity and job ID. Check jobs before stopping a shared machine.

共享环境中应为工作台设置令牌。只读用户仍能看到日志、配方和预测数据。局域网模式使用明文 HTTP，跨网络访问请配置 TLS 或 SSH 隧道。

## Inference · 推理服务

`puzuo serve` binds to loopback by default. Set `PUZUO_SERVE_TOKEN` for shared hosts and use TLS for remote traffic. The dashboard launches loopback services without forwarding parent tokens. A local inference endpoint can be accessed by other users on the same machine. Protect datasets, archives, model copies, checkpoint metadata and reports according to their contents.

共享主机上的推理接口应配置 `PUZUO_SERVE_TOKEN`。仅监听本机时，同一主机的其他用户也可能访问推理服务。
