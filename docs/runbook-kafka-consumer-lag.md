# Runbook: Kafka Consumer Group Lag Mitigation

## Purpose
Investigate and reduce growing Apache Kafka consumer group lag before message retention expires or downstream event processing breaches SLA.

## Symptoms
- `kafka_consumergroup_lag` increases continuously across one or more topic partitions.
- End-to-end event processing latency exceeds the 5-minute alert threshold.
- Consumer logs show repeated `CommitFailedException` or frequent group rebalances.

## Diagnosis
1. **Inspect partition lag**: Run `kafka-consumer-groups.sh --bootstrap-server <broker>:9092 --describe --group <group-id>` to see whether lag is skewed to a single hot partition or spread across all partitions.
2. **Check consumer health**: Look for slow downstream RPCs, poison-pill deserialization errors, or `max.poll.interval.ms` timeouts triggering rebalance storms.
3. **Verify broker throughput**: Confirm no under-replicated partitions (`UnderReplicatedPartitions == 0`) or broker disk saturation are throttling fetch requests.

## Remediation
1. **Scale consumers**: Increase consumer deployment replicas up to the topic's partition count so each partition has a dedicated active consumer.
2. **Isolate poison pills**: Route malformed messages that fail deserialization or schema validation to the Dead-Letter Queue (DLQ) topic so offset commits can advance.
3. **Tune poll settings**: Reduce `max.poll.records` or increase `max.poll.interval.ms` if batch processing routinely exceeds the poll timeout.
4. **Confirm recovery**: Re-run `kafka-consumer-groups.sh --describe` and verify `CURRENT-OFFSET` catches up to `LOG-END-OFFSET` with lag trending toward zero.
