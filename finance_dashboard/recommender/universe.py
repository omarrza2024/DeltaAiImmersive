"""Universe resolution: ETF holdings (live with static fallback), sectors, custom tickers."""

from __future__ import annotations

from typing import Callable

from finance_dashboard.models import UserInputError, dedupe_tickers, normalize_ticker
from finance_dashboard.recommender.models import FeatureName, RecommendationRequest

# These need one web request per stock (SEC filings / a rate-limited news API),
# so running them across a 500-stock index would never finish.
_PER_STOCK_FEATURES = {FeatureName.FUNDAMENTALS, FeatureName.SENTIMENT}
_TOP_HOLDINGS = 10

# Index memberships, refreshed December 2026. Every symbol was checked against
# Yahoo Finance for live prices, so nothing delisted reaches a dropdown.
# yfinance only exposes an ETF's top 10 holdings, hence the full lists here.
_SP500_BY_SECTOR: dict[str, list[str]] = {
    # Information Technology
    "XLK": [
        "ACN", "ADBE", "AMD", "AKAM", "APH", "ADI", "AAPL", "AMAT", "ANET", "ADSK",
        "AVGO", "CDNS", "CDW", "CIEN", "CSCO", "CTSH", "COHR", "GLW", "CRWD", "DDOG",
        "DELL", "P", "FFIV", "FICO", "FSLR", "FLEX", "FTNT", "IT", "GEN", "GDDY", "HPE",
        "HPQ", "IBM", "INTC", "INTU", "JBL", "KEYS", "KLAC", "LRCX", "LITE", "MRVL",
        "MCHP", "MU", "MSFT", "MPWR", "MSI", "NTAP", "NVDA", "NXPI", "OKTA", "ON",
        "ORCL", "PLTR", "PANW", "PTC", "Q", "QCOM", "ROP", "CRM", "SNDK", "STX", "NOW",
        "SWKS", "SMCI", "SNPS", "TEL", "TDY", "TER", "TXN", "TRMB", "TWLO", "TYL",
        "VRSN", "WDC", "WDAY", "ZBRA",
    ],
    # Health Care
    "XLV": [
        "ABT", "ABBV", "A", "ALGN", "AMGN", "BAX", "BDX", "BIIB", "BSX", "BMY", "CAH",
        "COR", "CNC", "CRL", "CI", "COO", "CVS", "DHR", "DVA", "DXCM", "EW", "ELV",
        "GEHC", "GILD", "HCA", "HSIC", "HUM", "IDXX", "ILMN", "INCY", "PODD", "ISRG",
        "IQV", "JNJ", "LH", "LLY", "MCK", "MDT", "MRK", "MTD", "MRNA", "PFE", "DGX",
        "REGN", "RMD", "RVTY", "ROIV", "SOLV", "STE", "SYK", "TMO", "UNH", "UHS",
        "VEEV", "VRTX", "VTRS", "WAT", "WST", "ZBH", "ZTS",
    ],
    # Financials
    "XLF": [
        "AFL", "ALL", "AXP", "AIG", "AMP", "AON", "APO", "ACGL", "ARES", "AJG", "AIZ",
        "BAC", "BRK-B", "BLK", "BX", "XYZ", "BNY", "BRO", "COF", "CBOE", "SCHW", "CB",
        "CINF", "C", "CFG", "CME", "COIN", "CPAY", "ERIE", "EG", "FDS", "FIS", "FITB",
        "FISV", "BEN", "GPN", "GL", "GS", "HIG", "HBAN", "IBKR", "ICE", "IVZ", "JKHY",
        "JPM", "KEY", "KKR", "L", "MTB", "MRSH", "MA", "MET", "MCO", "MS", "MSCI",
        "NDAQ", "NTRS", "PYPL", "PNC", "PFG", "PGR", "PRU", "RJF", "RF", "HOOD", "RKT",
        "SPGI", "STT", "SYF", "TROW", "TRV", "TFC", "USB", "V", "WRB", "WFC", "WTW",
    ],
    # Energy
    "XLE": [
        "APA", "BKR", "LNG", "CVX", "COP", "DVN", "FANG", "EOG", "EQT", "EXE", "XOM",
        "HAL", "KMI", "MPC", "OXY", "OKE", "PSX", "SLB", "TRGP", "TPL", "VLO", "WMB",
    ],
    # Consumer Discretionary
    "XLY": [
        "ABNB", "AMZN", "APTV", "AZO", "BBY", "BKNG", "CCL", "CVNA", "CMG", "DRI",
        "DECK", "DPZ", "DASH", "DHI", "EBAY", "EXPE", "F", "GRMN", "GM", "GPC", "HAS",
        "HLT", "HD", "LVS", "LEN", "LOW", "LULU", "MAR", "MCD", "MGM", "NKE", "NCLH",
        "NVR", "ORLY", "PHM", "RL", "ROST", "RCL", "SN", "SBUX", "TPR", "TSLA", "TJX",
        "TSCO", "ULTA", "WSM", "WYNN", "YUM",
    ],
    # Consumer Staples
    "XLP": [
        "MO", "ADM", "BF-B", "BG", "CASY", "CHD", "CLX", "KO", "CL", "STZ", "COST",
        "DG", "DLTR", "EL", "GIS", "HSY", "HRL", "KDP", "KMB", "KHC", "KR", "MKC",
        "MDLZ", "MNST", "PEP", "PM", "PG", "SJM", "SYY", "TGT", "TSN", "VYLR", "WMT",
    ],
    # Industrials
    "XLI": [
        "MMM", "AOS", "ALLE", "AME", "ADP", "AXON", "BE", "BA", "BR", "CHRW", "CARR",
        "CAT", "CTAS", "FIX", "CPRT", "CSX", "CMI", "DE", "DAL", "DOV", "DD", "ETN",
        "EME", "EMR", "EFX", "EXPD", "FAST", "FDX", "FDXF", "FERG", "FTV", "GE", "GEV",
        "GNRC", "GD", "HONA", "HON", "HWM", "HUBB", "HII", "IEX", "ITW", "IR", "JBHT",
        "J", "JCI", "LHX", "LDOS", "LII", "LMT", "MAS", "NDSN", "NSC", "NOC", "ODFL",
        "OTIS", "PCAR", "PH", "PAYX", "PNR", "PWR", "RSG", "ROK", "ROL", "RTX", "SNA",
        "LUV", "SWK", "TXT", "TT", "TDG", "UBER", "UNP", "UAL", "UPS", "URI", "VLTO",
        "VRSK", "VRT", "GWW", "WAB", "WM", "XYL",
    ],
    # Utilities
    "XLU": [
        "LNT", "AEE", "AEP", "AWK", "ATO", "CNP", "CMS", "ED", "CEG", "D", "DTE", "DUK",
        "EIX", "ETR", "EVRG", "ES", "EXC", "FE", "NEE", "NI", "NRG", "PCG", "PNW",
        "PPL", "PEG", "SRE", "SO", "VST", "WEC", "XEL",
    ],
    # Communication Services
    "XLC": [
        "GOOGL", "GOOG", "APP", "T", "CHTR", "CMCSA", "ECHO", "FOXA", "FOX", "LYV",
        "META", "NFLX", "NWSA", "NWS", "OMC", "RDDT", "SKYD", "TMUS", "TTWO", "TKO",
        "VZ", "DIS",
    ],
    # Real Estate
    "XLRE": [
        "AMT", "BXP", "CPT", "CBRE", "CSGP", "CCI", "DLR", "EQIX", "ESS", "EXR", "FRT",
        "DOC", "HST", "INVH", "IRM", "KIM", "MAA", "PLD", "PSA", "O", "REG", "SBAC",
        "SPG", "UDR", "VTR", "VICI", "VMRK", "WELL", "WY",
    ],
    # Materials
    "XLB": [
        "APD", "ALB", "AMCR", "AVY", "BALL", "CF", "CRH", "DOW", "ECL", "FCX", "IFF",
        "IP", "LIN", "LYB", "MLM", "NEM", "NUE", "PKG", "PPG", "SHW", "SW", "STLD",
        "VMC",
    ],
}

_SP500: list[str] = sorted(t for ts in _SP500_BY_SECTOR.values() for t in ts)

_NASDAQ100: list[str] = [
    "ADBE", "AMD", "ABNB", "GOOGL", "GOOG", "AMZN", "AEP", "AMGN", "ADI", "ANT", "AAPL",
    "AMAT", "APP", "ARM", "ASML", "ALAB", "ADSK", "ADP", "AXON", "BKR", "BKNG", "AVGO",
    "CDNS", "CTAS", "CSCO", "CCEP", "CMCSA", "CEG", "CPRT", "COST", "CRWD", "CSX",
    "DDOG", "FANG", "DASH", "EXC", "FAST", "FER", "FTNT", "GEHC", "GM", "GILD", "HLT",
    "HONA", "HON", "IDXX", "INTC", "INTU", "ISRG", "KDP", "KMB", "KLAC", "LRCX", "LIN",
    "LITE", "MAR", "MRVL", "MDLN", "MELI", "META", "MU", "MSFT", "MSTR", "MRNA", "MDLZ",
    "MPWR", "MNST", "NBIS", "NFLX", "NVDA", "NXPI", "ORLY", "PCAR", "PLTR", "PANW",
    "PAYX", "PYPL", "PDD", "PEP", "QCOM", "REGN", "RKLB", "ROP", "ROST", "SNDK", "STX",
    "SHOP", "SPCX", "SBUX", "SNPS", "TMUS", "TTWO", "TER", "TSLA", "TXN", "TRI", "VRTX",
    "WMT", "WDC", "WDAY", "XEL",
]

# Well-known stocks outside the indices above: international companies (US-traded
# ADRs, so prices are in dollars) and popular US names.
OTHER_POPULAR_STOCKS: list[str] = [
    "AA", "AAGIY", "AAL", "ABBNY", "ABEV", "ACHR", "ACI", "ADDYY", "ADYEY", "AEM",
    "AEO", "AFRM", "AIQUY", "ALIZY", "ALK", "ALLY", "AMC", "AMX", "AR", "ARE", "ASTS",
    "ASX", "ATEYY", "ATLKY", "AU", "AXAHY", "AXTA", "AZN", "B", "BABA", "BACHY",
    "BAESY", "BAM", "BAP", "BASFY", "BAYRY", "BBD", "BBVA", "BBWI", "BCS", "BDRFY",
    "BEKE", "BHP", "BIDU", "BILI", "BILL", "BIRK", "BJ", "BLDR", "BMO", "BMWKY", "BN",
    "BNPQY", "BNS", "BNTX", "BP", "BRDCY", "BROS", "BTI", "BUD", "BURL", "BWA", "BYDDY",
    "BYND", "CAG", "CAJPY", "CAVA", "CCJ", "CE", "CELH", "CFRUY", "CGC", "CHKP", "CHRD",
    "CHT", "CHWY", "CICHY", "CLF", "CM", "CMWAY", "CNI", "CNQ", "COLM", "COTY", "CP",
    "CPB", "CPNG", "CPRI", "CQP", "CRARY", "CROX", "CRWV", "CRZBY", "CSLLY", "CX",
    "CZR", "DANOY", "DB", "DBOEY", "DBSDY", "DBX", "DEO", "DHLGY", "DKNG", "DKS",
    "DNBBY", "DNZOY", "DOCU", "DRPRY", "DT", "DTEGY", "DUOL", "E", "EADSY", "EC", "ELF",
    "EMN", "ENB", "ENLAY", "ENPH", "EONGY", "EPAM", "EPD", "EQNR", "ERIC", "ESTC", "ET",
    "ETSY", "FCEL", "FIVE", "FIVN", "FJTSY", "FMC", "FMX", "FNMA", "FNV", "FRCOY",
    "FUTU", "GAP", "GFI", "GFS", "GGB", "GLNCY", "GLOB", "GME", "GPRO", "GRAB", "GSK",
    "GTLB", "GWRE", "H", "HDB", "HEINY", "HENKY", "HESAY", "HIMS", "HKXCY", "HMC",
    "HMY", "HSBC", "HTHIY", "HTHT", "HUBS", "IBDRY", "IBN", "ICLR", "IDCBY", "IDEXY",
    "IFNNY", "IMBBY", "INFY", "ING", "IONQ", "IOT", "ISNPY", "ITUB", "JBLU", "JD",
    "JOBY", "KB", "KEP", "KGC", "KMX", "KSS", "KT", "LCID", "LEVI", "LI", "LKQ", "LMND",
    "LNVGY", "LOGI", "LPL", "LRLCY", "LUMN", "LVMUY", "LW", "LYFT", "LYG", "M", "MANH",
    "MBGYY", "MBLY", "MDB", "MFC", "MFG", "MHK", "MITSY", "MNDY", "MOH", "MOS", "MPLX",
    "MPNGY", "MTCH", "MTN", "MUFG", "NET", "NGG", "NICE", "NIO", "NMR", "NOK", "NSANY",
    "NSRGY", "NTDOY", "NTES", "NTNX", "NTR", "NTTYY", "NU", "NVAX", "NVO", "NVS", "NVT",
    "NWG", "NYT", "OKLO", "ONON", "OPEN", "OSCR", "OVCHY", "PAAS", "PATH", "PAYC",
    "PBR", "PFGC", "PHG", "PINS", "PKX", "PLUG", "PNGAY", "POOL", "PROSY", "PSO",
    "PTON", "PUMSY", "QSR", "RACE", "RBLX", "RELX", "RH", "RHHBY", "RIO", "RIVN", "RNG",
    "RNLSY", "RRC", "RWEOY", "RY", "RYAAY", "RYCEY", "S", "SAFRY", "SAN", "SAP",
    "SBGSY", "SBSW", "SCCO", "SCGLY", "SE", "SFM", "SFTBY", "SG", "SHAK", "SHEL", "SHG",
    "SID", "SIEGY", "SIG", "SIRI", "SITM", "SKM", "SLF", "SMFG", "SMR", "SNAP", "SNOW",
    "SNY", "SOFI", "SONO", "SONY", "SPOT", "SSREY", "STLA", "STM", "SU", "SVNLY",
    "SWDBY", "TAP", "TCEHY", "TCOM", "TD", "TEAM", "TELNY", "TEVA", "TFX", "TKC", "TLK",
    "TLRY", "TM", "TOST", "TRP", "TSM", "TTD", "TTE", "TV", "TXRH", "U", "UAA", "UBS",
    "UL", "UMC", "UNCRY", "UOVEY", "UPST", "URBN", "VALE", "VFC", "VNOM", "VOD",
    "VWAGY", "VWDRY", "W", "WCN", "WEN", "WH", "WING", "WIT", "WIX", "WPM", "WPP",
    "XIACY", "XPEV", "YELP", "YPF", "YUMC", "ZM", "ZS", "ZTO", "ZURVY",
]

ETF_FALLBACK_HOLDINGS: dict[str, list[str]] = {
    "SPY": _SP500,
    "VOO": _SP500,
    "VTI": _SP500,
    "QQQ": _NASDAQ100,
    "DIA": [
        "AAPL", "AMGN", "AMZN", "AXP", "BA", "CAT", "CRM", "CSCO", "CVX", "DIS", "GS",
        "HD", "HON", "IBM", "JNJ", "JPM", "KO", "MCD", "MMM", "MRK", "MSFT", "NKE",
        "NVDA", "PG", "SHW", "TRV", "UNH", "V", "VZ", "WMT",
    ],
    # The Russell 2000 has ~2000 small-caps; this is a representative sample.
    "IWM": [
        "SMCI", "STRL", "ANF", "FTAI", "APPF", "ONTO", "MLI", "FLR", "FIX", "RMBS",
        "BMI", "MARA", "RIOT", "APP", "SPSC", "CRS", "AIT", "CRVL", "ENSG", "ACIW",
        "AX", "BOX", "CARS", "CECO", "CENTA", "CORT", "CRCT", "CTS", "DNOW", "ESE",
        "FBP", "FSS", "GPI", "HNI", "KRYS", "MATX", "MLKN",
    ],
    **_SP500_BY_SECTOR,
    "VGT": _SP500_BY_SECTOR["XLK"],
    "VHT": _SP500_BY_SECTOR["XLV"],
    "VFH": _SP500_BY_SECTOR["XLF"],
}

# Full-name display label for each supported ETF. The UI pairs these with
# the symbol so a user who doesn't memorize three-letter ETF tickers can
# still tell which fund they're picking.
ETF_DISPLAY_NAMES: dict[str, str] = {
    "SPY":  "SPDR S&P 500 ETF",
    "VOO":  "Vanguard S&P 500 ETF",
    "QQQ":  "Invesco QQQ Trust (Nasdaq 100)",
    "DIA":  "SPDR Dow Jones Industrial Average",
    "IWM":  "iShares Russell 2000 ETF",
    "VTI":  "Vanguard Total Stock Market ETF",
    "XLK":  "Technology Select Sector SPDR",
    "XLV":  "Health Care Select Sector SPDR",
    "XLF":  "Financial Select Sector SPDR",
    "XLE":  "Energy Select Sector SPDR",
    "XLY":  "Consumer Discretionary Select Sector SPDR",
    "XLP":  "Consumer Staples Select Sector SPDR",
    "XLI":  "Industrial Select Sector SPDR",
    "XLU":  "Utilities Select Sector SPDR",
    "XLC":  "Communication Services Select Sector SPDR",
    "XLRE": "Real Estate Select Sector SPDR",
    "XLB":  "Materials Select Sector SPDR",
    "VGT":  "Vanguard Information Technology ETF",
    "VHT":  "Vanguard Health Care ETF",
    "VFH":  "Vanguard Financials ETF",
}

# Sector universes drawn from across the supported ETFs; selectable without an ETF.
PREDEFINED_UNIVERSES: dict[str, list[str]] = {
    "Tech": ["AAPL", "MSFT", "NVDA", "AVGO", "GOOGL", "META", "AMD", "CRM", "ADBE", "ORCL"],
    "Medical": ["LLY", "UNH", "JNJ", "ABBV", "MRK", "TMO", "PFE", "AMGN", "ISRG", "VRTX"],
    "Finance": ["JPM", "BRK-B", "V", "MA", "BAC", "WFC", "GS", "MS", "BLK", "AXP"],
    "Energy": ["XOM", "CVX", "COP", "EOG", "SLB", "MPC", "PSX", "OXY", "WMB", "VLO"],
    "Consumer": ["AMZN", "TSLA", "HD", "MCD", "WMT", "PG", "COST", "KO", "PEP", "NKE"],
    "Industrials": ["CAT", "GE", "HON", "UNP", "BA", "DE", "UPS", "LMT", "ETN", "RTX"],
    "Communications": ["META", "GOOGL", "GOOG", "NFLX", "DIS", "VZ", "T", "CMCSA", "TTWO", "TMUS"],
    "Utilities": ["NEE", "SO", "DUK", "SRE", "AEP", "D", "EXC", "XEL", "ED", "PCG"],
    "Real Estate": ["PLD", "AMT", "EQIX", "WELL", "SPG", "DLR", "O", "PSA", "CCI", "EXR"],
    "Materials": ["LIN", "SHW", "ECL", "APD", "FCX", "NEM", "CTVA", "DD", "NUE", "DOW"],
}


def _yfinance_holdings(etf: str) -> list[str]:
    """Fetch top holdings for an ETF from Yahoo Finance."""
    import yfinance as yf

    holdings = yf.Ticker(etf).funds_data.top_holdings
    return [str(s) for s in holdings.index] if holdings is not None else []


class UniverseProvider:
    """Resolves a request's universe sources into one deduplicated ticker list."""

    def __init__(self, holdings_fetcher: Callable[[str], list[str]] | None = None):
        self._holdings_fetcher = holdings_fetcher or _yfinance_holdings

    def etf_holdings(self, etf: str, *, top_only: bool = False) -> list[str]:
        """Every known holding, largest first when Yahoo's top 10 is available."""
        if etf not in ETF_FALLBACK_HOLDINGS:
            raise UserInputError(
                f"Unknown ETF: {etf}. Supported: {', '.join(sorted(ETF_FALLBACK_HOLDINGS))}"
            )
        try:
            live = self._holdings_fetcher(etf)
        except Exception:
            live = []
        holdings = dedupe_tickers(
            [normalize_ticker(t) for t in live] + ETF_FALLBACK_HOLDINGS[etf]
        )
        return holdings[:_TOP_HOLDINGS] if top_only else holdings

    def resolve(self, request: RecommendationRequest) -> list[str]:
        """Union of ETF holdings, selected universes, and custom tickers, in that order."""
        tickers: list[str] = []
        if request.etf:
            top_only = bool(_PER_STOCK_FEATURES.intersection(request.features))
            tickers.extend(self.etf_holdings(request.etf, top_only=top_only))
        for universe in request.universes:
            if universe not in PREDEFINED_UNIVERSES:
                raise UserInputError(
                    f"Unknown universe: {universe}. "
                    f"Supported: {', '.join(sorted(PREDEFINED_UNIVERSES))}"
                )
            tickers.extend(PREDEFINED_UNIVERSES[universe])
        tickers.extend(normalize_ticker(t) for t in request.custom_tickers)

        tickers = dedupe_tickers([t for t in tickers if t])
        if not tickers:
            raise UserInputError(
                "Select at least one source: an ETF, a predefined universe, or custom tickers."
            )
        return tickers
