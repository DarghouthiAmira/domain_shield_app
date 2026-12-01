import os
import requests
import streamlit as st
from urllib.parse import urlparse


def extract_clean_domain(raw_input: str) -> str:
    """Extrait le nom de domaine propre à partir d'une URL ou d'un domaine."""
    text = raw_input.strip().lower()
    if not text.startswith(("http://", "https://")):
        text = "http://" + text
    parsed = urlparse(text)
    domain = parsed.hostname or raw_input.strip().lower()
    return domain.removeprefix("www.")


def normalize_url(raw_input: str) -> str:
    """Normalise la cible en URL complète pour les API basées sur les URL."""
    text = raw_input.strip()
    if not text.startswith(("http://", "https://")):
        return f"https://{text}"
    return text


def get_phishark_api_key() -> str | None:
    """Récupère la clé API Phishark sans lever d'erreur si secrets.toml est absent."""
    api_key = os.getenv("PHISHARK_API_KEY")
    if api_key:
        return api_key
    try:
        return st.secrets.get("PHISHARK_API_KEY", None)
    except Exception:
        return None


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_tweetfeed_blocklist() -> set:
    """Télécharge et met en cache (1h) la liste des domaines malveillants récents de TweetFeed."""
    try:
        resp = requests.get(
            "https://api.tweetfeed.live/v1/week/domain",
            timeout=5,
            headers={"Accept": "application/json"},
        )
        if resp.status_code == 200:
            data = resp.json()
            return {
                extract_clean_domain(item.get("value", ""))
                for item in data
                if item.get("value")
            }
    except Exception:
        pass
    return set()


def check_urlhaus(domain: str) -> dict | None:
    """Interroge l'API publique URLhaus (abuse.ch) sur le domaine."""
    try:
        resp = requests.post(
            "https://urlhaus-api.abuse.ch/v1/host/",
            data={"host": domain},
            timeout=5,
        )
        if resp.status_code == 200:
            res = resp.json()
            if res.get("query_status") == "ok" and res.get("url_count", 0) > 0:
                threat_type = res.get("urls", [{}])[0].get("threat", "Malware / Phishing")
                return {
                    "is_reported": True,
                    "source": "URLhaus (abuse.ch)",
                    "details": f"Domaine signalé ({res.get('url_count')} URL(s) malveillante(s) — Type : {threat_type})",
                }
    except Exception:
        pass
    return None


def check_phishark(raw_input: str, domain: str) -> dict | None:
    """
    Interroge Phishark (app.phishark.io) pour vérifier si le lien ou domaine
    a fait l'objet d'une réclamation/signalement de phishing.
    """
    target_url = normalize_url(raw_input)
    api_key = get_phishark_api_key()

    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    try:
        resp = requests.get(
            "https://app.phishark.io/api/v1/check",
            params={"url": target_url, "domain": domain},
            headers=headers,
            timeout=5,
        )
        if resp.status_code == 200:
            data = resp.json()
            is_hit = (
                data.get("is_phishing") is True
                or data.get("reported") is True
                or str(data.get("status", "")).lower() in {"malicious", "phishing", "reported", "found"}
                or bool(data.get("matches"))
            )
            if is_hit:
                brand = data.get("target") or data.get("brand")
                extra = f" (Cible usurpée : {brand})" if brand else ""
                return {
                    "is_reported": True,
                    "source": "Phishark (app.phishark.io)",
                    "details": f"Lien ou domaine signalé comme phishing sur Phishark{extra}.",
                }
    except Exception:
        pass
    return None


def check_threat_intelligence(raw_input: str) -> dict:
    """
    Cascade de vérification Threat Intelligence avant l'analyse lexicale ML :
    1. URLhaus (abuse.ch)
    2. Phishark (app.phishark.io)
    3. TweetFeed Live OSINT
    """
    domain = extract_clean_domain(raw_input)

    # 1. URLhaus (Malware / C2 / Phishing)
    urlhaus_hit = check_urlhaus(domain)
    if urlhaus_hit:
        return urlhaus_hit

    # 2. Phishark (Réclamations & signalements Phishing)
    phishark_hit = check_phishark(raw_input, domain)
    if phishark_hit:
        return phishark_hit

    # 3. TweetFeed (Flux OSINT communautaire 7 derniers jours)
    tweetfeed_domains = fetch_tweetfeed_blocklist()
    if domain in tweetfeed_domains:
        return {
            "is_reported": True,
            "source": "TweetFeed Live OSINT",
            "details": "Domaine répertorié dans les signalements communautaires récents (7 derniers jours).",
        }

    return {
        "is_reported": False,
        "source": None,
        "details": "Aucun signalement connu dans les bases Threat Intelligence (URLhaus, Phishark, TweetFeed).",
    }