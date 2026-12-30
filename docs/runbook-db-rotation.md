# Runbook: Database Credential Rotation

## Purpose
Rotate primary PostgreSQL application credentials without service downtime using a dual-credential strategy managed through AWS Secrets Manager and PgBouncer.

## Prerequisites
- Administrative access to the PostgreSQL cluster (`rds_superuser` or equivalent role).
- Permission to update secrets in AWS Secrets Manager (`prod/postgres/app-credentials`).
- Access to the PgBouncer admin console and application deployment pipeline.

## Procedure
1. **Create the staging credential**: Generate a high-entropy password and create or update the secondary database role (`app_writer_next`) with identical schema grants to `app_writer_current`.
2. **Stage the new secret version**: Write the new username and password into AWS Secrets Manager with the `AWSPENDING` staging label.
3. **Verify connectivity**: Run a read/write smoke check against PostgreSQL using the `AWSPENDING` credentials before switching traffic.
4. **Promote the secret**: Move the `AWSCURRENT` label to the new secret version and trigger a rolling restart of application pods so they pick up the rotated database password.
5. **Reload PgBouncer**: Execute `RELOAD;` in the PgBouncer admin console to refresh `userlist.txt` without dropping active client connections.
6. **Revoke the previous credential**: After confirming zero active sessions on `app_writer_current` via `pg_stat_activity`, lock and expire the old database role.

## Rollback
If connection errors spike during rollout, revert the `AWSCURRENT` label in AWS Secrets Manager to the `AWSPREVIOUS` version and re-run the rolling restart before the old role is revoked.
