"""Protocol versioning utilities."""

PROTOCOL_VERSION = "0.1.0"


def is_compatible(remote_version: str, local_version: str = PROTOCOL_VERSION) -> bool:
    """Check major.minor compatibility between C# bridge and Python client."""
    try:
        r_parts = [int(x) for x in remote_version.split(".")[:2]]
        l_parts = [int(x) for x in local_version.split(".")[:2]]
    except (ValueError, AttributeError):
        return False
    return len(r_parts) == 2 and len(l_parts) == 2 and r_parts[0] == l_parts[0] and r_parts[1] == l_parts[1]
