from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CompanyConfig:
    name: str
    aliases: tuple[str, ...]
    focus_technologies: tuple[str, ...]
    web_keywords: tuple[str, ...]


@dataclass(frozen=True)
class TechnologyConfig:
    name: str
    aliases: tuple[str, ...]
    positive_terms: tuple[str, ...]
    negative_terms: tuple[str, ...]
    primary_companies: tuple[str, ...]


COMPANY_CONFIGS: tuple[CompanyConfig, ...] = (
    CompanyConfig("Samsung", ("samsung",), ("HBM4", "PIM", "CXL"), ("semiconductor", "memory", "hbm", "cxl")),
    CompanyConfig("SK hynix", ("sk hynix", "skhynix", "hynix"), ("HBM4", "PIM", "CXL"), ("semiconductor", "memory", "hbm4", "hbm", "pim", "cxl")),
    CompanyConfig("Micron", ("micron",), ("HBM4", "PIM", "CXL"), ("semiconductor", "memory", "dram", "hbm", "cxl")),
    CompanyConfig("AMD", ("amd",), ("HBM4", "PIM", "CXL"), ("semiconductor", "gpu", "accelerator", "hbm", "cxl")),
    CompanyConfig("Intel", ("intel",), ("HBM4", "PIM", "CXL"), ("semiconductor", "processor", "memory", "pim", "cxl")),
)

TECHNOLOGY_CONFIGS: tuple[TechnologyConfig, ...] = (
    TechnologyConfig(
        "HBM4",
        ("hbm4", "high bandwidth memory", "hbm"),
        ("sample", "shipment", "mass production", "bandwidth", "stack", "12-hi", "verification", "commercial"),
        ("delay", "issue", "yield", "thermal", "limitation", "bottleneck"),
        ("Samsung", "SK hynix", "Micron"),
    ),
    TechnologyConfig(
        "PIM",
        ("processing-in-memory", "processing in memory", "pim", "aim", "hbm-pim", "fimdram"),
        ("prototype", "architecture", "accelerator", "inference", "throughput", "commercialize"),
        ("challenge", "overhead", "limitation", "software", "adoption", "cost"),
        ("Samsung", "SK hynix", "Micron"),
    ),
    TechnologyConfig(
        "CXL",
        ("compute express link", "cxl", "cxl.mem", "cxl.cache"),
        ("ecosystem", "controller", "memory pooling", "type-3", "switch", "expansion"),
        ("latency", "security", "scalability", "issue", "limitation", "demo stage"),
        ("Intel", "AMD", "Samsung", "SK hynix", "Micron"),
    ),
)

TECHNOLOGIES: tuple[str, ...] = tuple(item.name for item in TECHNOLOGY_CONFIGS)
COMPANIES: tuple[str, ...] = tuple(item.name for item in COMPANY_CONFIGS)


def company_alias_map() -> dict[str, tuple[str, ...]]:
    return {item.name: item.aliases for item in COMPANY_CONFIGS}


def technology_alias_map() -> dict[str, tuple[str, ...]]:
    return {item.name: item.aliases for item in TECHNOLOGY_CONFIGS}
