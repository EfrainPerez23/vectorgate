# Runbook: TLS Certificate Renewal and Expiration Recovery

## Purpose
Renew expiring or failed X.509 TLS certificates managed by `cert-manager` and restore HTTPS termination on public Ingress controllers.

## Symptoms
- Synthetic probes report `x509: certificate has expired` or `SSL_ERROR_EXPIRED_CERT_ALERT`.
- `certmanager_certificate_expiration_timestamp_seconds` drops below the 14-day warning threshold.
- `CertificateRequest` or `Order` objects remain stuck in `Pending` or `Invalid`.

## Diagnosis
1. **Inspect the certificate live**: Run `openssl s_client -connect api.example.com:443 -servername api.example.com </dev/null 2>/dev/null | openssl x509 -noout -dates -issuer`.
2. **Check cert-manager resources**: Run `kubectl describe certificate <cert-name> -n <namespace>` and inspect associated `Order` and `Challenge` events.
3. **Identify ACME failure cause**: Verify whether HTTP-01 validation is blocked by WAF/network policies or DNS-01 propagation failed to create the `_acme-challenge` TXT record.

## Remediation
1. **Fix ACME challenge path**: Unblock `/.well-known/acme-challenge/` on the Ingress or verify the DNS provider API token used by the `ClusterIssuer`.
2. **Force renewal**: Delete the failed `CertificateRequest` or trigger renewal with `cmctl renew <cert-name> -n <namespace>`.
3. **Verify TLS secret reload**: Confirm the target Kubernetes TLS `Secret` updates its `tls.crt` timestamp and re-run `openssl s_client` to validate the new `notAfter` date.
