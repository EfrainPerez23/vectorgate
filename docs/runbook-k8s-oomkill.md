# Runbook: Kubernetes OOMKilled Pod Recovery

## Purpose
Diagnose and resolve Kubernetes pods repeatedly terminating with `OOMKilled` (container exit code `137`) due to exceeding configured cgroup memory limits.

## Symptoms
- Pod status cycles through `OOMKilled` and `CrashLoopBackOff`.
- Alert `KubePodOOMKilled` fires in Prometheus/Alertmanager.
- Container termination state reports `reason: OOMKilled` and `exitCode: 137`.

## Diagnosis
1. **Inspect termination state**: Run `kubectl describe pod <pod-name> -n <namespace>` and confirm `Last State: Terminated` with `Reason: OOMKilled`.
2. **Check memory utilization**: Query `container_memory_working_set_bytes` against `kube_pod_container_resource_limits` in Grafana to distinguish steady memory leaks from sudden traffic spikes.
3. **Capture heap profile**: For surviving replicas, trigger a heap dump or pprof memory profile before restarting to identify allocating code paths.

## Remediation
1. **Immediate stabilization**: Increase `resources.limits.memory` and `resources.requests.memory` in the Deployment manifest by 25%–50% and apply the rollout.
2. **Runtime tuning**: Align language runtime memory ceilings (such as JVM `-XX:MaxRAMPercentage` or Node.js `--max-old-space-size`) to stay below 80% of the container cgroup limit.
3. **Follow-up**: File an engineering ticket with the captured heap profile if working set memory grows monotonically over time.
