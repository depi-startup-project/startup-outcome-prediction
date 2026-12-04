"""
Phase 6 External Enrichment Module (Analyst Context Only — NEVER a Model Input).

Architectural Note:
- Clearbit was acquired by HubSpot (2023) and its standalone API was sunset for non-HubSpot
  customers (and its Logo API retired in Dec 2025).
- Even when a live enrichment API (e.g., People Data Labs, Crunchbase Live, HubSpot Breeze)
  is available, it returns a company's *current* state — which causes severe look-ahead leakage
  if fed into a model trained on historical T0 snapshots (2005–2009).
- Therefore, this module displays supplementary company context (estimated headcount, tech stack,
  hiring momentum) to the analyst alongside the model score, strictly decoupled from inference.
"""

from __future__ import annotations

import os
from typing import Any

import requests

SAMPLE_PROFILES: dict[str, dict[str, Any]] = {
    "stripe.com": {
        "company_name": "Stripe",
        "domain": "stripe.com",
        "employee_count": 8000,
        "estimated_stage": "Late-Stage / Enterprise",
        "tech_stack": ["Ruby", "Go", "React", "AWS", "Kubernetes", "PostgreSQL"],
        "hiring_signal": "Active engineering & enterprise sales hiring",
        "hq_location": "South San Francisco, CA, USA",
        "source": "Curated Sample Profile (offline demo)",
    },
    "notion.so": {
        "company_name": "Notion",
        "domain": "notion.so",
        "employee_count": 650,
        "estimated_stage": "Growth",
        "tech_stack": ["TypeScript", "React", "Node.js", "PostgreSQL", "AWS"],
        "hiring_signal": "Steady product & AI team expansion",
        "hq_location": "San Francisco, CA, USA",
        "source": "Curated Sample Profile (offline demo)",
    },
    "acme-demo.io": {
        "company_name": "Acme Demo AI",
        "domain": "acme-demo.io",
        "employee_count": 14,
        "estimated_stage": "Seed",
        "tech_stack": ["Python", "FastAPI", "Next.js", "Postgres", "Docker"],
        "hiring_signal": "2 open ML engineer roles",
        "hq_location": "New York, NY, USA",
        "source": "Curated Sample Profile (offline demo)",
    },
}


def enrich_company(domain: str, category: str = "software") -> dict[str, Any]:
    """
    Fetch supplementary analyst context for a new deal's domain.

    Uses People Data Labs API if `PDL_API_KEY` is configured in the environment;
    otherwise returns a curated sample or deterministic placeholder profile so the
    UI works cleanly offline without breaking.
    """
    clean_domain = (domain or "").strip().lower().replace("https://", "").replace("http://", "").split("/")[0]
    if not clean_domain:
        return {
            "status": "no_domain",
            "message": "Enter a company domain (e.g., stripe.com or acme-demo.io) to load analyst enrichment context.",
            "used_in_model": False,
        }

    pdl_key = os.getenv("PDL_API_KEY")
    if pdl_key:
        try:
            resp = requests.get(
                "https://api.peopledatalabs.com/v5/company/enrich",
                params={"website": clean_domain},
                headers={"X-Api-Key": pdl_key},
                timeout=6,
            )
            if resp.status_code == 200:
                d = resp.json()
                return {
                    "status": "live_api",
                    "company_name": d.get("display_name") or clean_domain,
                    "domain": clean_domain,
                    "employee_count": d.get("employee_count"),
                    "estimated_stage": d.get("size") or "Unknown",
                    "tech_stack": d.get("tags", [])[:8],
                    "hiring_signal": f"LinkedIn followers: {d.get('linkedin_follower_count', 'N/A')}",
                    "hq_location": (d.get("location") or {}).get("name", "Unknown"),
                    "source": "People Data Labs Live API",
                    "used_in_model": False,
                }
        except Exception:
            pass

    if clean_domain in SAMPLE_PROFILES:
        profile = dict(SAMPLE_PROFILES[clean_domain])
        profile["status"] = "sample_profile"
        profile["used_in_model"] = False
        return profile

    # Deterministic offline fallback for arbitrary domains
    tech_by_cat = {
        "software": ["Python", "TypeScript", "AWS", "PostgreSQL", "Docker"],
        "biotech": ["R", "Python", "AWS Batch", "Benchling", "Snowflake"],
        "web": ["React", "Node.js", "Cloudflare", "Redis", "MongoDB"],
        "mobile": ["Swift", "Kotlin", "Firebase", "GraphQL", "AWS"],
        "ecommerce": ["Shopify / Next.js", "Stripe", "Snowflake", "Segment"],
    }
    return {
        "status": "fallback_demo",
        "company_name": clean_domain.split(".")[0].replace("-", " ").title(),
        "domain": clean_domain,
        "employee_count": "N/A (set PDL_API_KEY for live lookup)",
        "estimated_stage": "Early-Stage (unverified)",
        "tech_stack": tech_by_cat.get(category, ["Python", "Cloud Infrastructure", "SQL"]),
        "hiring_signal": "Connect PDL_API_KEY for live headcount & hiring velocity",
        "hq_location": "Unknown (offline fallback)",
        "source": "Offline Fallback (Clearbit standalone API deprecated; PDL_API_KEY not set)",
        "used_in_model": False,
    }
