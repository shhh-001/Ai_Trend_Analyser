import json
import os
import re
from datetime import datetime
from io import BytesIO
from typing import Any, Dict, List, Optional
 
from dotenv import load_dotenv
from fpdf import FPDF
from groq import Groq
 
load_dotenv()
 
MODEL_NAME = "llama-3.3-70b-versatile"
 
INDUSTRIES = [
    "EV Industry",
    "Logistics",
    "Finance",
    "Retail",
    "Healthcare",
    "Startups",
    "Technology Sector",
]
 
SYSTEM_ANALYST_PROMPT = """
You are a senior market intelligence analyst for an AI investment research platform.
Produce practical, current-sounding, boardroom-ready analysis using only professional business reasoning.
Do not claim live browsing. If asked for latest news, synthesize likely public market themes and say "recent market signals" instead of pretending to quote live articles.
Return precise, concise, decision-grade output. Be thorough and provide rich, detailed analysis.
All scores must be realistic integers between 0 and 100.
"""
 
COMPANY_SCHEMA = {
    "company": "",
    "industry": "",
    "overview": "",
    "market_position": "",
    "public_perception": "",
    "news_intelligence": [],
    "business_trends": [],
    "sentiment": {
        "label": "Neutral",
        "confidence": 0,
        "investor_confidence": 0,
        "explanation": "",
    },
    "swot": {
        "strengths": [],
        "weaknesses": [],
        "opportunities": [],
        "threats": [],
    },
    "scores": {
        "trend_score": 0,
        "risk_score": 0,
        "investment_safety_score": 0,
        "growth_score": 0,
        "market_strength_score": 0,
    },
    "growth_indicators": [],
    "risks": [],
    "strategic_opportunities": [],
    "recommendation": "WATCHLIST",
    "explainable_ai": {
        "recommendation_reason": "",
        "risk_reason": "",
        "key_factors": [],
    },
    "executive_summary": "",
    "competitive_landscape": "",
    "financial_outlook": "",
    "innovation_index": 0,
    "esg_score": 0,
    "market_cap_tier": "",
    "analyst_consensus": "",
    "price_target_outlook": "",
    "catalysts": [],
    "headwinds": [],
}
 
INDUSTRY_SCHEMA = {
    "industry": "",
    "sector_trends": [],
    "industry_swot": {
        "strengths": [],
        "weaknesses": [],
        "opportunities": [],
        "threats": [],
    },
    "growth_opportunities": [],
    "market_risks": [],
    "strategic_recommendations": [],
    "scores": {
        "sector_growth_score": 0,
        "risk_score": 0,
        "innovation_score": 0,
        "investment_attractiveness": 0,
    },
    "executive_summary": "",
    "top_players": [],
    "emerging_technologies": [],
    "regulatory_environment": "",
    "market_size_outlook": "",
    "disruption_risk": "",
    "investment_themes": [],
    "five_year_outlook": "",
}
 
COMPARISON_SCHEMA = {
    "company_a": "",
    "company_b": "",
    "summary": "",
    "comparison_table": [],
    "swot_differences": [],
    "strategic_opportunities": [],
    "scores": {
        "company_a": {
            "trend_score": 0,
            "risk_score": 0,
            "market_strength_score": 0,
            "opportunity_score": 0,
            "innovation_score": 0,
            "esg_score": 0,
        },
        "company_b": {
            "trend_score": 0,
            "risk_score": 0,
            "market_strength_score": 0,
            "opportunity_score": 0,
            "innovation_score": 0,
            "esg_score": 0,
        },
    },
    "winner_by_category": [],
    "final_view": "",
    "recommendation_a": "WATCHLIST",
    "recommendation_b": "WATCHLIST",
    "head_to_head_verdict": "",
    "investor_preference": "",
}
 
FORECAST_SCHEMA = {
    "company": "",
    "horizon": "",
    "quarterly_outlook": [],
    "annual_projections": [],
    "scenario_analysis": {
        "bull_case": "",
        "base_case": "",
        "bear_case": "",
    },
    "key_assumptions": [],
    "forecast_confidence": 0,
    "price_catalysts": [],
    "risk_events": [],
    "macro_factors": [],
    "sector_tailwinds": [],
    "technical_outlook": "",
    "fundamental_outlook": "",
}
 
PORTFOLIO_SCHEMA = {
    "companies": [],
    "portfolio_summary": "",
    "diversification_score": 0,
    "overall_risk": "",
    "overall_return_potential": "",
    "sector_allocation": [],
    "rebalancing_suggestions": [],
    "top_pick": "",
    "weakest_link": "",
    "portfolio_sentiment": "",
}
 
 
class MarketIntelligenceAgent:
    def __init__(self) -> None:
        self.api_key = os.getenv("GROQ_API_KEY", "").strip()
        self.client = Groq(api_key=self.api_key) if self.api_key else None
 
    @property
    def configured(self) -> bool:
        return bool(self.client)
 
    def _complete(self, prompt: str, temperature: float = 0.25, max_tokens: int = 4000) -> str:
        if not self.client:
            raise RuntimeError("Groq API key is missing. Add GROQ_API_KEY to the .env file.")
 
        response = self.client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_ANALYST_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return response.choices[0].message.content or ""
 
    def _json_prompt(self, task: str, schema: Dict[str, Any]) -> str:
        return f"""
{task}
 
Return ONLY valid JSON. Do not include markdown fences, explanations, or trailing comments.
Use this exact structure and fill every field with decision-grade content:
{json.dumps(schema, indent=2)}
 
Scoring rules:
- All scores must be realistic integers from 0 to 100.
- risk_score means business/investment risk, where 100 is highest risk.
- recommendation must be INVEST, WATCHLIST, or AVOID.
- INVEST requires strong trend and safety signals (trend_score > 65, risk_score < 40).
- AVOID requires high risk or weak market outlook (risk_score > 65 or trend_score < 35).
- WATCHLIST is for mixed or uncertain signals.
- Provide at least 4-6 items in every list field.
"""
 
    def _extract_json(self, text: str, schema: Dict[str, Any]) -> Dict[str, Any]:
        cleaned = text.strip()
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
 
        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", cleaned, re.DOTALL)
            if not match:
                return schema.copy()
            try:
                parsed = json.loads(match.group(0))
            except json.JSONDecodeError:
                return schema.copy()
 
        return self._merge_schema(schema, parsed)
 
    def _merge_schema(self, default: Any, value: Any) -> Any:
        if isinstance(default, dict):
            result = {}
            value = value if isinstance(value, dict) else {}
            for key, fallback in default.items():
                result[key] = self._merge_schema(fallback, value.get(key, fallback))
            for key, extra in value.items():
                if key not in result:
                    result[key] = extra
            return result
        if isinstance(default, list):
            return value if isinstance(value, list) else default
        if isinstance(default, int):
            try:
                return max(0, min(100, int(float(value))))
            except (TypeError, ValueError):
                return default
        return value if value not in (None, "") else default
 
    def analyze_company(self, company: str, industry_hint: str = "") -> Dict[str, Any]:
        task = f"""
Create a complete AI Predictive Trend Intelligence report for company: {company}.
Industry hint selected by user: {industry_hint or "infer from company"}.
 
Required coverage:
- Detailed company overview, history, and industry identification
- Current market position and competitive landscape
- Public perception, brand sentiment, and media signals
- Recent market intelligence and business signals (at least 6 items)
- Business trends affecting the company (at least 5 items)
- Sentiment label (Positive/Neutral/Negative), confidence %, investor confidence %
- Comprehensive SWOT analysis (at least 4 items per quadrant)
- Precise trend score, risk score, investment safety score, growth score, market strength score
- Growth indicators (at least 5 items)
- Key risks (at least 4 items)
- Strategic opportunities (at least 4 items)
- Final recommendation: INVEST, WATCHLIST, or AVOID
- Explainable AI: recommendation reason, risk reason, key factors (at least 4)
- Executive summary (3-4 paragraphs)
- Financial outlook assessment
- Innovation index score (0-100)
- ESG score (0-100)
- Market cap tier (Mega/Large/Mid/Small/Micro Cap)
- Analyst consensus view
- Price target outlook
- Key catalysts (at least 4)
- Key headwinds (at least 4)
"""
        prompt = self._json_prompt(task, COMPANY_SCHEMA)
        return self._extract_json(self._complete(prompt), COMPANY_SCHEMA)
 
    def analyze_industry(self, industry: str) -> Dict[str, Any]:
        task = f"""
Create a comprehensive industry intelligence brief for: {industry}.
 
Include:
- Sector-specific trends (at least 6)
- Industry SWOT (at least 4 per quadrant)
- Growth opportunities (at least 5)
- Market risks (at least 4)
- Strategic recommendations (at least 4)
- Top players/companies in this sector (at least 5)
- Emerging technologies disrupting this sector (at least 4)
- Regulatory environment overview
- Market size outlook
- Disruption risk assessment
- Key investment themes (at least 4)
- Five-year sector outlook
- All four scores: sector_growth_score, risk_score, innovation_score, investment_attractiveness
"""
        prompt = self._json_prompt(task, INDUSTRY_SCHEMA)
        return self._extract_json(self._complete(prompt), INDUSTRY_SCHEMA)
 
    def compare_companies(self, company_a: str, company_b: str) -> Dict[str, Any]:
        task = f"""
Compare {company_a} vs {company_b} for a premium investment intelligence dashboard.
 
Provide:
- Executive comparison summary
- Detailed comparison table (at least 8 comparison dimensions as objects with 'metric', 'company_a', 'company_b' keys)
- SWOT differences (at least 5 items)
- Strategic opportunities unique to each (at least 4)
- Scores for both: trend_score, risk_score, market_strength_score, opportunity_score, innovation_score, esg_score
- Winner by category (list objects with 'category' and 'winner' keys, at least 6 categories)
- Final analyst view
- Investment recommendation for each: INVEST, WATCHLIST, or AVOID
- Head-to-head verdict
- Investor preference rationale
"""
        prompt = self._json_prompt(task, COMPARISON_SCHEMA)
        data = self._extract_json(self._complete(prompt), COMPARISON_SCHEMA)
        data["company_a"] = data.get("company_a") or company_a
        data["company_b"] = data.get("company_b") or company_b
        return data
 
    def forecast_company(self, company: str, horizon: str = "12 months") -> Dict[str, Any]:
        schema = FORECAST_SCHEMA.copy()
        task = f"""
Generate a forward-looking market forecast for {company} over a {horizon} horizon.
 
Include:
- Quarterly outlook (4 quarters with 'quarter', 'outlook', 'confidence' keys)
- Annual projections (3 years with 'year', 'revenue_growth', 'outlook' keys)
- Scenario analysis: bull case, base case, bear case (2-3 sentences each)
- Key assumptions (at least 5)
- Forecast confidence score (0-100)
- Price catalysts (at least 4)
- Risk events to watch (at least 4)
- Macro factors influencing forecast (at least 4)
- Sector tailwinds (at least 3)
- Technical outlook summary
- Fundamental outlook summary
"""
        prompt = self._json_prompt(task, schema)
        result = self._extract_json(self._complete(prompt), schema)
        result["company"] = result.get("company") or company
        result["horizon"] = result.get("horizon") or horizon
        return result
 
    def analyze_portfolio(self, companies: List[str]) -> Dict[str, Any]:
        schema = PORTFOLIO_SCHEMA.copy()
        task = f"""
Analyze the following investment portfolio of companies: {', '.join(companies)}.
 
Provide:
- Portfolio summary (2-3 paragraphs)
- Diversification score (0-100)
- Overall risk level (Low/Medium/High/Very High)
- Overall return potential
- Sector allocation breakdown (list with 'sector', 'percentage', 'companies' keys)
- Rebalancing suggestions (at least 3)
- Top pick from the portfolio
- Weakest link in the portfolio
- Portfolio sentiment (Bullish/Neutral/Bearish)
"""
        prompt = self._json_prompt(task, schema)
        result = self._extract_json(self._complete(prompt), schema)
        result["companies"] = result.get("companies") or companies
        return result
 
    def ask_assistant(self, question: str, context: Optional[Dict[str, Any]] = None) -> str:
        compact_context = json.dumps(context or {}, indent=2)[:9000]
        prompt = f"""
Answer the user as a professional AI market analyst. Be thorough, specific, and data-driven.
 
User question:
{question}
 
Available dashboard context:
{compact_context}
 
Guidelines:
- Be direct, analytical, and practical.
- Structure your response with clear sections if the answer is long.
- If recommending investment action, mention uncertainty and key risk factors.
- Do not invent live news sources.
- Use metrics and scores where relevant.
- Conclude with a clear analyst recommendation or action point.
"""
        return self._complete(prompt, temperature=0.35, max_tokens=1500).strip()
 
    def generate_market_brief(self, topic: str) -> str:
        prompt = f"""
Generate a professional morning market intelligence brief about: {topic}
 
Format as a structured analyst note with:
1. Situation Overview (2-3 sentences)
2. Key Market Signals (3-4 bullet points)
3. Risk Factors (2-3 bullet points)
4. Analyst Recommendation (1-2 sentences)
 
Keep it concise, professional, and actionable. No markdown headers, use plain text with clear labels.
"""
        return self._complete(prompt, temperature=0.3, max_tokens=800).strip()
 
 
# ─── PDF GENERATION ───────────────────────────────────────────────────────────
 
def _safe_text(value: Any) -> str:
    text = str(value if value is not None else "")
    text = text.replace("\u2013", "-").replace("\u2014", "-").replace("\u2022", "-")
    text = text.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    return text.encode("latin-1", "replace").decode("latin-1")
 
 
def _write_bullets(pdf: FPDF, items: List[Any], max_items: int = 10) -> None:
    for item in items[:max_items]:
        pdf.multi_cell(0, 7, _safe_text(f"  \u2022  {item}"))
 
 
def _section(pdf: FPDF, title: str, color: tuple = (30, 30, 60)) -> None:
    pdf.ln(4)
    pdf.set_fill_color(*color)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 9, _safe_text(f"  {title}"), ln=True, fill=True)
    pdf.set_text_color(0, 0, 0)
    pdf.set_font("Arial", "", 10)
    pdf.ln(1)
 
 
def _divider(pdf: FPDF) -> None:
    pdf.set_draw_color(180, 180, 200)
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(2)
 
 
def generate_pdf_report(company_data: Dict[str, Any]) -> bytes:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
 
    company = company_data.get("company", "Company Intelligence Report")
    scores = company_data.get("scores", {})
    sentiment = company_data.get("sentiment", {})
    swot = company_data.get("swot", {})
    explainable = company_data.get("explainable_ai", {})
    recommendation = company_data.get("recommendation", "WATCHLIST")
 
    rec_colors = {"INVEST": (0, 150, 80), "AVOID": (200, 40, 40), "WATCHLIST": (180, 130, 0)}
    rec_color = rec_colors.get(recommendation, (100, 100, 100))
 
    # ── HEADER ──
    pdf.set_fill_color(15, 20, 50)
    pdf.rect(0, 0, 220, 42, "F")
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Arial", "B", 20)
    pdf.set_y(6)
    pdf.cell(0, 10, _safe_text("AI Predictive Trend Intelligence System"), ln=True, align="C")
    pdf.set_font("Arial", "", 11)
    pdf.cell(0, 7, _safe_text("Intelligent Market Forecasting and Opportunity Detection Platform"), ln=True, align="C")
    pdf.set_font("Arial", "I", 9)
    pdf.cell(0, 7, _safe_text(f"Business Intelligence Report: {company}  |  {datetime.now().strftime('%d %b %Y, %I:%M %p')}"), ln=True, align="C")
    pdf.set_y(48)
    pdf.set_text_color(0, 0, 0)
 
    # ── RECOMMENDATION BADGE ──
    pdf.set_fill_color(*rec_color)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Arial", "B", 14)
    pdf.cell(0, 12, _safe_text(f"  ANALYST RECOMMENDATION: {recommendation}"), ln=True, fill=True)
    pdf.set_text_color(0, 0, 0)
    pdf.ln(2)
 
    # ── SCORES ──
    _section(pdf, "Investment Dashboard Scores", (25, 50, 120))
    score_data = [
        ("Trend Score", scores.get("trend_score", 0)),
        ("Risk Score", scores.get("risk_score", 0)),
        ("Investment Safety", scores.get("investment_safety_score", 0)),
        ("Growth Score", scores.get("growth_score", 0)),
        ("Market Strength", scores.get("market_strength_score", 0)),
    ]
    pdf.set_font("Arial", "", 10)
    for label, val in score_data:
        bar_width = int(val * 1.5)
        pdf.cell(55, 7, _safe_text(f"{label}:"), border=0)
        pdf.cell(15, 7, _safe_text(f"{val}/100"), border=0)
        pdf.set_fill_color(50, 120, 220)
        pdf.cell(bar_width, 5, "", fill=True)
        pdf.ln(7)
    pdf.set_font("Arial", "", 10)
    pdf.cell(0, 7, _safe_text(f"Sentiment: {sentiment.get('label', 'Neutral')}  |  Confidence: {sentiment.get('confidence', 0)}%  |  Investor Confidence: {sentiment.get('investor_confidence', 0)}%"), ln=True)
    _divider(pdf)
 
    # ── EXECUTIVE SUMMARY ──
    _section(pdf, "Executive Summary", (20, 80, 130))
    pdf.multi_cell(0, 7, _safe_text(company_data.get("executive_summary", "")))
    _divider(pdf)
 
    # ── COMPANY OVERVIEW ──
    _section(pdf, "Company Overview & Market Position", (30, 100, 80))
    pdf.multi_cell(0, 7, _safe_text(company_data.get("overview", "")))
    pdf.ln(2)
    pdf.set_font("Arial", "B", 10)
    pdf.cell(0, 7, "Market Position:", ln=True)
    pdf.set_font("Arial", "", 10)
    pdf.multi_cell(0, 7, _safe_text(company_data.get("market_position", "")))
    pdf.set_font("Arial", "B", 10)
    pdf.cell(0, 7, "Public Perception:", ln=True)
    pdf.set_font("Arial", "", 10)
    pdf.multi_cell(0, 7, _safe_text(company_data.get("public_perception", "")))
    _divider(pdf)
 
    # ── NEWS INTELLIGENCE ──
    _section(pdf, "Recent Market Signals & News Intelligence", (80, 40, 120))
    _write_bullets(pdf, company_data.get("news_intelligence", []))
    _divider(pdf)
 
    # ── BUSINESS TRENDS ──
    _section(pdf, "Business Trends & Market Dynamics", (40, 100, 120))
    _write_bullets(pdf, company_data.get("business_trends", []))
    _divider(pdf)
 
    # ── SWOT ──
    _section(pdf, "SWOT Analysis", (20, 60, 100))
    for title, key, color in [
        ("Strengths", "strengths", (0, 130, 70)),
        ("Weaknesses", "weaknesses", (180, 60, 60)),
        ("Opportunities", "opportunities", (0, 100, 160)),
        ("Threats", "threats", (160, 100, 0)),
    ]:
        pdf.set_fill_color(*color)
        pdf.set_text_color(255, 255, 255)
        pdf.set_font("Arial", "B", 10)
        pdf.cell(0, 7, _safe_text(f"  {title}"), fill=True, ln=True)
        pdf.set_text_color(0, 0, 0)
        pdf.set_font("Arial", "", 10)
        _write_bullets(pdf, swot.get(key, []))
    _divider(pdf)
 
    # ── GROWTH INDICATORS ──
    _section(pdf, "Growth Indicators", (0, 110, 90))
    _write_bullets(pdf, company_data.get("growth_indicators", []))
 
    # ── RISK ANALYSIS ──
    _section(pdf, "Risk Analysis", (150, 40, 40))
    _write_bullets(pdf, company_data.get("risks", []))
    pdf.multi_cell(0, 7, _safe_text(explainable.get("risk_reason", "")))
 
    # ── STRATEGIC OPPORTUNITIES ──
    _section(pdf, "Strategic Opportunities", (0, 100, 130))
    _write_bullets(pdf, company_data.get("strategic_opportunities", []))
 
    # ── CATALYSTS & HEADWINDS ──
    pdf.add_page()
    _section(pdf, "Key Catalysts", (0, 130, 80))
    _write_bullets(pdf, company_data.get("catalysts", []))
 
    _section(pdf, "Key Headwinds", (160, 80, 0))
    _write_bullets(pdf, company_data.get("headwinds", []))
 
    # ── FINANCIAL OUTLOOK ──
    _section(pdf, "Financial Outlook", (40, 60, 140))
    pdf.multi_cell(0, 7, _safe_text(company_data.get("financial_outlook", "")))
 
    # ── EXPLAINABLE AI ──
    _section(pdf, "Explainable AI Decision Engine", (60, 20, 100))
    pdf.set_font("Arial", "B", 10)
    pdf.cell(0, 7, "Recommendation Rationale:", ln=True)
    pdf.set_font("Arial", "", 10)
    pdf.multi_cell(0, 7, _safe_text(explainable.get("recommendation_reason", "")))
    pdf.set_font("Arial", "B", 10)
    pdf.cell(0, 7, "Key Decision Factors:", ln=True)
    pdf.set_font("Arial", "", 10)
    _write_bullets(pdf, explainable.get("key_factors", []))
 
    # ── ADDITIONAL INTEL ──
    _section(pdf, "Additional Intelligence", (30, 80, 100))
    pdf.set_font("Arial", "", 10)
    pdf.cell(0, 7, _safe_text(f"Innovation Index: {company_data.get('innovation_index', 0)}/100"), ln=True)
    pdf.cell(0, 7, _safe_text(f"ESG Score: {company_data.get('esg_score', 0)}/100"), ln=True)
    pdf.cell(0, 7, _safe_text(f"Market Cap Tier: {company_data.get('market_cap_tier', '')}"), ln=True)
    pdf.cell(0, 7, _safe_text(f"Analyst Consensus: {company_data.get('analyst_consensus', '')}"), ln=True)
    pdf.cell(0, 7, _safe_text(f"Price Target Outlook: {company_data.get('price_target_outlook', '')}"), ln=True)
 
    # ── FOOTER ──
    pdf.ln(8)
    _divider(pdf)
    pdf.set_font("Arial", "I", 8)
    pdf.set_text_color(100, 100, 100)
    pdf.cell(0, 6, _safe_text("DISCLAIMER: This report is AI-generated for educational purposes only. Not financial advice. Consult a qualified financial advisor before making investment decisions."), ln=True, align="C")
    pdf.cell(0, 6, _safe_text(f"AI Predictive Trend Intelligence System  |  Generated: {datetime.now().strftime('%d %b %Y, %I:%M %p')}"), ln=True, align="C")
 
    result = pdf.output(dest="S")
    if isinstance(result, str):
        return result.encode("latin-1", "replace")
    if isinstance(result, bytearray):
        return bytes(result)
    if isinstance(result, bytes):
        return result
    buffer = BytesIO()
    buffer.write(result)
    return buffer.getvalue()
 
 
def generate_comparison_pdf(comp_data: Dict[str, Any]) -> bytes:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
 
    co_a = comp_data.get("company_a", "Company A")
    co_b = comp_data.get("company_b", "Company B")
 
    # Header
    pdf.set_fill_color(15, 20, 50)
    pdf.rect(0, 0, 220, 38, "F")
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Arial", "B", 18)
    pdf.set_y(5)
    pdf.cell(0, 10, "AI Competitive Intelligence Report", ln=True, align="C")
    pdf.set_font("Arial", "", 11)
    pdf.cell(0, 7, _safe_text(f"{co_a}  vs  {co_b}"), ln=True, align="C")
    pdf.set_font("Arial", "I", 9)
    pdf.cell(0, 7, _safe_text(f"Generated: {datetime.now().strftime('%d %b %Y, %I:%M %p')}"), ln=True, align="C")
    pdf.set_y(44)
    pdf.set_text_color(0, 0, 0)
 
    _section(pdf, "Executive Comparison Summary", (25, 50, 120))
    pdf.multi_cell(0, 7, _safe_text(comp_data.get("summary", "")))
    _divider(pdf)
 
    _section(pdf, "Head-to-Head Score Comparison", (30, 80, 130))
    scores_a = comp_data.get("scores", {}).get("company_a", {})
    scores_b = comp_data.get("scores", {}).get("company_b", {})
    metrics = ["trend_score", "risk_score", "market_strength_score", "opportunity_score", "innovation_score", "esg_score"]
    pdf.set_font("Arial", "B", 10)
    pdf.cell(60, 7, "Metric", border=1)
    pdf.cell(50, 7, _safe_text(co_a), border=1, align="C")
    pdf.cell(50, 7, _safe_text(co_b), border=1, align="C")
    pdf.ln()
    pdf.set_font("Arial", "", 10)
    for m in metrics:
        label = m.replace("_", " ").title()
        val_a = scores_a.get(m, 0)
        val_b = scores_b.get(m, 0)
        pdf.cell(60, 7, _safe_text(label), border=1)
        pdf.cell(50, 7, _safe_text(str(val_a)), border=1, align="C")
        pdf.cell(50, 7, _safe_text(str(val_b)), border=1, align="C")
        pdf.ln()
    _divider(pdf)
 
    _section(pdf, "Winners by Category", (60, 20, 100))
    for item in comp_data.get("winner_by_category", []):
        if isinstance(item, dict):
            pdf.multi_cell(0, 7, _safe_text(f"  {item.get('category','')}: {item.get('winner','')}"))
 
    _section(pdf, "SWOT Differences", (80, 40, 120))
    _write_bullets(pdf, comp_data.get("swot_differences", []))
 
    _section(pdf, "Head-to-Head Verdict", (15, 80, 60))
    pdf.multi_cell(0, 7, _safe_text(comp_data.get("head_to_head_verdict", "")))
    pdf.multi_cell(0, 7, _safe_text(f"Investor Preference: {comp_data.get('investor_preference','')}"))
 
    _section(pdf, "Recommendations", (20, 60, 100))
    pdf.cell(0, 7, _safe_text(f"  {co_a}: {comp_data.get('recommendation_a', 'WATCHLIST')}"), ln=True)
    pdf.cell(0, 7, _safe_text(f"  {co_b}: {comp_data.get('recommendation_b', 'WATCHLIST')}"), ln=True)
 
    pdf.ln(4)
    _divider(pdf)
    pdf.set_font("Arial", "I", 8)
    pdf.set_text_color(100, 100, 100)
    pdf.cell(0, 6, "DISCLAIMER: AI-generated for educational purposes only. Not financial advice.", ln=True, align="C")
 
    result = pdf.output(dest="S")
    if isinstance(result, str):
        return result.encode("latin-1", "replace")
    if isinstance(result, bytearray):
        return bytes(result)
    return result if isinstance(result, bytes) else bytes(result)