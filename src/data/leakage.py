"""Columns that must NEVER become model features (identity / time / free text).
They may still be kept as metadata for drawing graph edges."""
DENY_EXACT = {
    # endpoints / identity
    "src_ip", "dst_ip", "src_port", "dst_port", "ip.src_host", "ip.dst_host",
    "arp.src.proto_ipv4", "arp.dst.proto_ipv4", "tcp.srcport", "tcp.dstport", "udp.port",
    # time
    "ts", "frame.time", "icmp.transmit_timestamp", "Timestamp",
    # free text / payloads / ids
    "http.file_data", "http.request.uri.query", "http.request.full_uri", "http.referer",
    "tcp.payload", "tcp.options", "dns.qry.name", "mqtt.msg", "mqtt.topic",
    "ssl_subject", "ssl_issuer", "http_uri", "http_user_agent", "dns_query", "weird_name",
    "weird_addl", "udp.stream", "tcp.seq", "tcp.ack", "tcp.ack_raw", "mbtcp.trans_id",
    # per-packet checksums / counters: capture artefacts, not behaviour (data audit)
    "tcp.checksum", "icmp.checksum", "icmp.seq_le",
    # labels (must never leak into X)
    "label", "type", "Attack_label", "Attack_type",
}


def leaky_columns(columns) -> list[str]:
    """Return the subset of `columns` that is deny-listed."""
    return [c for c in columns if c in DENY_EXACT]


def assert_no_leakage(feature_names) -> None:
    bad = leaky_columns(feature_names)
    if bad:
        raise ValueError(f"leaky columns in features: {bad}")
