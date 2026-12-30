# Runbook: Redis Sentinel Primary Failover

## Purpose
Handle unplanned Redis primary outages or execute a controlled primary failover using Redis Sentinel while preventing split-brain writes.

## Symptoms
- Application logs report `READONLY You can't write against a read only replica` or Redis connection timeouts.
- Sentinel alerts indicate `+sdown` or `+odown` on the monitored primary (`mymaster`).
- Cache hit ratio drops sharply and latency spikes across session-dependent endpoints.

## Diagnosis
1. **Query Sentinel quorum**: Connect to a Sentinel node and run `SENTINEL master mymaster` and `SENTINEL ckquorum mymaster` to confirm quorum health.
2. **Inspect replication state**: Run `INFO replication` on each Redis node to verify `role`, `master_link_status`, and `master_repl_offset`.
3. **Check for split-brain**: Confirm `min-replicas-to-write` and `min-replicas-max-lag` are enforced so an isolated old primary cannot accept stale writes.

## Remediation
1. **Trigger controlled failover**: If automatic failover has not promoted a healthy replica, execute `SENTINEL failover mymaster` from a healthy Sentinel instance.
2. **Validate new primary**: Run `SENTINEL get-master-addr-by-name mymaster` and verify the promoted node reports `role:master` and accepts test `SET`/`GET` commands.
3. **Recover former primary**: Restart the degraded node so it rejoins the topology as a replica and completes `PSYNC` with the new primary.
4. **Reset client pools**: If stale connections persist, recycle application Redis connection pools to clear cached primary endpoints.
