from pydantic import BaseModel, ConfigDict, Field, SecretStr


class SftpStorageConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    host: str | None = Field(
        default=None,
        description="Default SSH/SFTP server hostname (override via VECTORGATE_STORAGE_SFTP_HOST).",
    )
    port: int = Field(
        default=22,
        gt=0,
        le=65535,
        description="Default SSH/SFTP server port (override via VECTORGATE_STORAGE_SFTP_PORT).",
    )
    username: str | None = Field(
        default=None,
        description=(
            "Default SSH/SFTP username (override via VECTORGATE_STORAGE_SFTP_USERNAME)."
        ),
    )
    password: SecretStr | None = Field(
        default=None,
        description=(
            "Optional SSH/SFTP password (override via VECTORGATE_STORAGE_SFTP_PASSWORD)."
        ),
    )
    key_path: str | None = Field(
        default=None,
        description=(
            "Optional path to an SSH private key file "
            "(override via VECTORGATE_STORAGE_SFTP_KEY_PATH)."
        ),
    )
    key_passphrase: SecretStr | None = Field(
        default=None,
        description=(
            "Optional passphrase for an encrypted SSH private key "
            "(override via VECTORGATE_STORAGE_SFTP_KEY_PASSPHRASE)."
        ),
    )
    known_hosts_path: str | None = Field(
        default=None,
        description=(
            "Optional path to an SSH known_hosts file for strict host-key verification "
            "(override via VECTORGATE_STORAGE_SFTP_KNOWN_HOSTS_PATH)."
        ),
    )
    trust_unknown_host: bool = Field(
        default=False,
        description=(
            "Allow connecting to SSH/SFTP hosts not present in known_hosts "
            "(override via VECTORGATE_STORAGE_SFTP_TRUST_UNKNOWN_HOST)."
        ),
    )
