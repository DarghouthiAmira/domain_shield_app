import difflib
import numpy as np

# Marques fréquemment usurpées dans les campagnes de phishing
TARGET_BRANDS = [
    "paypal", "microsoft", "google", "apple", "amazon", "facebook",
    "instagram", "netflix", "whatsapp", "linkedin", "binance", "coinbase",
    "dhl", "fedex", "laposte", "orange", "free", "impots", "ameli", "caf",
    "societegenerale", "bnpparibas", "creditagricole", "bnp", "wise", "revolut"
]

# Mots-clés d'ingénierie sociale fréquents dans les URL/domaines de phishing
PHISHING_KEYWORDS = [
    "login", "signin", "verify", "verification", "secure", "security",
    "account", "update", "auth", "authentication", "confirm", "wallet",
    "support", "billing", "invoice", "unlock", "recover", "alert", "webmail",
    "portal", "service", "client", "banque", "bank", "pay", "bonus", "promo"
]

# Extensions (TLD) à forte prévalence d'abus statistiques
HIGH_RISK_TLDS = {
    "xyz", "top", "club", "online", "site", "info", "biz", "tk", "ml",
    "ga", "cf", "gq", "work", "click", "link", "live", "support", "icu", "vip"
}


def detect_typosquatting(sld: str) -> str | None:
    """Détecte si le SLD imite une marque connue (typosquatting ou combosquatting)."""
    clean_sld = sld.lower()
    # Normalisation basique des substitutions visuelles (leetspeak)
    normalized = (
        clean_sld.replace("0", "o")
        .replace("1", "l")
        .replace("3", "e")
        .replace("4", "a")
        .replace("5", "s")
        .replace("@", "a")
    )

    for brand in TARGET_BRANDS:
        # Cas 1 : La marque est incluse dans un domaine composé (ex: paypal-verify)
        if brand in normalized and normalized != brand:
            return f"Combosquatting potentiel ciblant la marque « {brand} »"

        # Cas 2 : Similarité orthographique élevée sans être identique (ex: paypa1, microsft)
        ratio = difflib.SequenceMatcher(None, normalized, brand).ratio()
        if 0.78 <= ratio < 1.0 and abs(len(normalized) - len(brand)) <= 2:
            return f"Typosquatting potentiel imitant « {brand} » (similarité : {round(ratio * 100)}%)"

    return None


def explain_prediction(
    domain: str,
    feats: np.ndarray,
    proba_malicious: float,
    ti_result: dict | None = None,
) -> list[dict]:
    """
    Génère une liste structurée de facteurs explicatifs (XAI) justifiant le verdict.
    Chaque élément contient : level ('high' | 'medium' | 'low'), title, detail.
    """
    reasons = []
    parts = domain.lower().split(".")
    sld = parts[-2] if len(parts) >= 2 else parts[0]
    tld = parts[-1] if len(parts) >= 2 else ""

    total_len = int(feats[0])
    sld_len = int(feats[1])
    entropy = float(feats[2])
    subdomains = int(feats[3])
    digit_ratio = float(feats[4])
    vowel_ratio = float(feats[5])
    hyphen_count = int(feats[6])
    max_consonants = int(feats[7])

    # 1. Facteur Threat Intelligence (si signalé en amont)
    if ti_result and ti_result.get("is_reported"):
        reasons.append({
            "level": "high",
            "title": f"Corrélation Threat Intelligence ({ti_result.get('source')})",
            "detail": ti_result.get("details", "Domaine activement répertorié dans une base OSINT."),
        })

    # 2. Détection de Typosquatting / Combosquatting
    typo_msg = detect_typosquatting(sld)
    if typo_msg:
        reasons.append({
            "level": "high",
            "title": "Usurpation d'identité visuelle détectée",
            "detail": f"{typo_msg} dans le domaine principal (« {sld} »).",
        })

    # 3. Mots-clés d'ingénierie sociale (n-grammes sémantiques)
    matched_kw = [kw for kw in PHISHING_KEYWORDS if kw in domain.lower()]
    if matched_kw:
        reasons.append({
            "level": "high" if len(matched_kw) >= 2 else "medium",
            "title": "N-grammes d'ingénierie sociale identifiés",
            "detail": f"Présence de termes sensibles associés au phishing : {', '.join(f'« {k} »' for k in matched_kw)}.",
        })

    # 4. Entropie de Shannon (signature DGA)
    if entropy >= 3.35:
        reasons.append({
            "level": "high",
            "title": f"Entropie de Shannon élevée ({entropy:.2f} bits)",
            "detail": "Distribution aléatoire des caractères caractéristique d'un algorithme de génération de domaines (DGA).",
        })
    elif entropy >= 2.95 and proba_malicious >= 35:
        reasons.append({
            "level": "medium",
            "title": f"Entropie lexicale modérément élevée ({entropy:.2f} bits)",
            "detail": "Complexité supérieure à un nom de domaine courant (seuil standard < 2.95 bits).",
        })

    # 5. Séquence de consonnes consécutives
    if max_consonants >= 5:
        reasons.append({
            "level": "high",
            "title": f"Séquence anormale de {max_consonants} consonnes consécutives",
            "detail": "Chaîne difficilement prononçable typique d'un domaine généré automatiquement.",
        })
    elif max_consonants == 4 and vowel_ratio < 0.25:
        reasons.append({
            "level": "medium",
            "title": f"Faible ratio de voyelles ({vowel_ratio * 100:.1f}%)",
            "detail": f"Déséquilibre phonétique avec {max_consonants} consonnes consécutives.",
        })

    # 6. Ratio de chiffres dans le SLD
    if digit_ratio >= 0.20:
        reasons.append({
            "level": "high",
            "title": f"Forte proportion de chiffres ({digit_ratio * 100:.1f}%)",
            "detail": "L'insertion massive de caractères numériques dans le nom de domaine est un marqueur fréquent de DGA/spam.",
        })
    elif digit_ratio > 0 and proba_malicious >= 35:
        reasons.append({
            "level": "medium",
            "title": f"Présence de chiffres dans le domaine ({digit_ratio * 100:.1f}%)",
            "detail": "Utilisation de caractères numériques pouvant indiquer une substitution (ex. 0 pour o, 1 pour l).",
        })

    # 7. Longueur, tirets et sous-domaines
    if hyphen_count >= 2:
        reasons.append({
            "level": "medium",
            "title": f"Structure fragmentée ({hyphen_count} tirets)",
            "detail": "L'accumulation de tirets est couramment employée pour imiter des portails officiels.",
        })

    if total_len >= 26 or subdomains >= 2:
        reasons.append({
            "level": "medium",
            "title": f"Longueur ou profondeur élevée ({total_len} car., {subdomains} sous-domaine(s))",
            "detail": "Structure longue pouvant servir à masquer la véritable racine du domaine sur navigateur mobile.",
        })

    # 8. Extension (TLD) à risque statistique
    if tld in HIGH_RISK_TLDS and proba_malicious >= 35:
        reasons.append({
            "level": "medium",
            "title": f"Extension de premier niveau surveillée (.{tld})",
            "detail": f"Le TLD « .{tld} » présente statistiquement un taux élevé d'enregistrements malveillants.",
        })

    # Cas légitime : aucun facteur de risque détecté -> Explication rassurante
    if not reasons:
        reasons.append({
            "level": "low",
            "title": f"Entropie naturelle ({entropy:.2f} bits) & structure équilibrée",
            "detail": f"Longueur standard ({sld_len} car. pour le SLD), ratio voyelles/consonnes cohérent ({vowel_ratio * 100:.0f}% de voyelles) et absence de motifs d'usurpation.",
        })
        if subdomains == 0 and hyphen_count == 0 and digit_ratio == 0:
            reasons.append({
                "level": "low",
                "title": "Empreinte lexicale pure (sans bruit syntaxique)",
                "detail": "Aucun chiffre, tiret ou sous-domaine imbriqué suspect n'a été relevé par l'extracteur.",
            })

    return reasons[:4]