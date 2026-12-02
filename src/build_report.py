"""Generate the editable research report and a compact six-page PDF from tables."""
import csv
from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,PageBreak,Image,KeepTogether
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def read(path):
    with path.open() as f:return list(csv.DictReader(f))

def run(root):
    root=Path(root);report=root/"report"
    empirical={r["method"]:r for r in read(root/"results/empirical/method_comparison.csv")}
    simulation=read(root/"results/simulation/aggregate_metrics.csv")
    def sim(method,metric):
        return next(float(r["mean"]) for r in simulation if r["scenario"]=="abrupt_location"
                    and r["strength"]=="1.0" and r["segment"]=="post"
                    and r["method"]==method and r["metric"]==metric)
    def p(method,key):return float(empirical[method][key])
    fixed=sim("fixed_cqr","coverage");roll=sim("rolling_cqr_168","coverage")
    md=f"""# Calibration Window Length and Prediction Reliability under Temporal Distribution Shift

## Abstract
We study the interaction between calibration-window length and prediction-interval reliability for sequential London bike-sharing demand forecasts. A previously selected gradient-boosted quantile model was reconstructed from its documented development-only recipe; a Phase 3 point booster supplies a residual-conformal comparator. We independently implement signed conformalized quantile regression (CQR) with the finite-sample order statistic, validate its rank behavior in exchangeable synthetic repetitions, and compare fixed, expanding, and five rolling score windows in 17 controlled scenario/strength combinations (100 independent replicates each). Under a synthetic abrupt location shift of strength 1, post-change fixed CQR coverage was {fixed:.3f} versus {roll:.3f} for rolling W=168, with widths {sim("fixed_cqr","mean_width"):.2f} and {sim("rolling_cqr_168","mean_width"):.2f}. On 3,323 common retrospective London test forecasts, fixed CQR covered {p("fixed_cqr","coverage"):.2%} and the prespecified rolling W=168 policy covered {p("rolling_cqr_168","coverage"):.2%}. Neither temporal method has the standard exchangeable finite-sample guarantee. The data's timezone, label-release delay and previous holdout exposure are unresolved, and the original serialized Phase 4 model was unavailable for byte comparison.

## 1. Introduction and related work
Demand forecasts need an uncertainty range as well as a point estimate. Conformalized quantile regression combines an input-dependent base quantile interval with an empirical score correction [1]. This work independently implements that core on a different dataset and asks how score history length affects performance under time variation. Gibbs and Candès [2] study adaptive conformal inference under shift; our rolling-score policy is distinct from their adaptive-alpha procedure. This is a portfolio research study, not a new coverage theorem or a replication of either paper's experiments.

## 2. Data and forecasting design
The supplied London CSV has 17,414 rows, covering 2015-01-04 through 2017-01-03. It aggregates TfL bike rentals and joined weather/holiday fields [3]. Development ends before 2016-03-17; formal calibration covers 2016-03-17 to 2016-08-10; test ends before 2017-01-04. The raw, cleaned and split SHA-256 values in `configs/research_protocol.json` match the inherited project. The source has 30 non-unit clock transitions and 130 apparent missing labels; the timezone and daylight-saving treatment remain unknown.

Our inherited proxy issues a forecast for recorded key t at t−1, assuming the preceding completed count has been released. Exact-key lags 1/24/168, a complete trailing 24-count mean and cyclic/calendar indicators are used. The target count and realized target-hour weather are excluded. The Phase 3 point model is boost_80_2. The selected Phase 4 quantile recipe uses separate 0.05, 0.50 and 0.95 gradient-boosted regressors with 200 trees, learning rate .05, depth 3 and minimum leaf 20; rowwise quantiles are sorted and clipped to zero. Rebuilt development OOF width is 543.55 and interval score 738.73 over 1,952 keys. The original report gave width 543.55 and score 738.77. The original model package was unavailable, so empirical results are labeled reconstructed.

## 3. Methods
For frozen ordered quantile endpoints l(x), u(x), the signed score is S_i=max(l(X_i)-Y_i, Y_i-u(X_i)). With n calibration scores and alpha=.1, k=ceil((n+1)(1-alpha)); Q is the kth smallest score, or +infinity if k>n. The closed set is [l(x)-Q,u(x)+Q], intersected with nonnegative count support for London. Negative Q can shrink or empty it; exceptional sets have explicit status. The point comparator applies the same rank to absolute residual scores. The exchangeable-score argument gives marginal coverage at least 1-alpha, conditional on the frozen training fit and the relevant exchangeability assumptions. Serial dependence and shift remove that automatic guarantee.

The fixed policy freezes the initial 3,290 eligible calibration scores. Expanding and rolling policies use only eligible, previously released scores, with W in {24,72,168,336,720}; each W requires a full pool. All nine methods are evaluated on the same 3,323 structurally eligible test targets. Coverage is closed-set membership, width is upper minus lower and the 90% interval score is width + 20 times each lower/upper miss distance. The operational reference W=168 was frozen before this reconstruction; the prior cloud evaluation already exposed test outcomes, so this is retrospective.

## 4. Synthetic verification and simulation
Independent exchangeable normal-score runs with one new target per calibration sample recover the continuous rank probabilities: n=9 yields 90.40% versus exact 90%; n=24 yields 91.54% in 5,000 runs versus exact 92%, and 91.844% in 50,000 runs (95% Monte Carlo interval 91.604–92.084%). n=8 returns full support. The smaller negative deviation is ordinary Monte Carlo variability, not a failed theorem.

The sequential synthetic DGP has a seasonal mean, observed covariate, heteroskedastic scale and a standardized AR(1) innovation; its analytic base quantiles are fixed to the unshifted independent-error formula. There are 1,440 initial calibration and 2,880 test steps, with shift onset at test offset 720. Seventeen scenario/strength cases cover location, gradual, variance, covariate, dependence and combined shifts. One hundred independent replicates per case pair all policies on the same generated stream. For abrupt location strength 1, post-plateau fixed CQR covered {fixed:.2%}, width {sim("fixed_cqr","mean_width"):.2f} and interval score {sim("fixed_cqr","mean_interval_score"):.2f}; W=168 covered {roll:.2%}, width {sim("rolling_cqr_168","mean_width"):.2f} and score {sim("rolling_cqr_168","mean_interval_score"):.2f}. These are scenario-specific effects.

## 5. Retrospective London results
The reconstruction has 3,290 eligible calibration and 3,323 common test forecasts, generating 29,907 method predictions. Raw quantiles cover {p("raw_qr","coverage"):.2%}. Fixed CQR covers {p("fixed_cqr","coverage"):.2%}, mean width {p("fixed_cqr","mean_width"):.2f} and score {p("fixed_cqr","mean_interval_score"):.2f}. The W=168 reference covers {p("rolling_cqr_168","coverage"):.2%}, width {p("rolling_cqr_168","mean_width"):.2f} and score {p("rolling_cqr_168","mean_interval_score"):.2f}. W=24 covers {p("rolling_cqr_24","coverage"):.2%} with width {p("rolling_cqr_24","mean_width"):.2f}; W=720 covers {p("rolling_cqr_720","coverage"):.2%} with width {p("rolling_cqr_720","mean_width"):.2f}. No single W dominates every criterion. Two episodes meet the frozen descriptive rule of trailing-168 coverage below 85% for 24 consecutive endpoints. Neither episode establishes a causal shift.

## 6. Discussion and conclusion
The controlled abrupt-shift scenario illustrates the cost of stale fixed calibration and the wider intervals needed for recent-score adaptation. London shows a smaller and criterion-dependent difference: the prespecified weekly-history window has coverage closer to 90%, yet its width and interval score are slightly higher than fixed CQR. The simulation does not identify London's DGP. A single dependent series and earlier test exposure rule out a clean generalization claim. The recorded clock does not verify physical elapsed hours or actual release latency; changing those assumptions may alter eligible forecasts. Reproducing the original Phase 4 model bytes, documenting operational label release, and obtaining a genuinely unused stream would improve future validation. Rolling calibration should not be conflated with ACI or model retraining.

## References
1. Romano, Y., Patterson, E., & Candès, E. J. (2019). Conformalized Quantile Regression. NeurIPS 32. https://proceedings.neurips.cc/paper/2019/hash/5103c3584b063c431bd1268e9b5e76fb-Abstract.html
2. Gibbs, I., & Candès, E. (2021). Adaptive Conformal Inference Under Distribution Shift. NeurIPS 34. https://proceedings.neurips.cc/paper_files/paper/2021/hash/0d441de75945e5acbc865406fc9a2559-Abstract.html
3. Mavrodiev, H. London bike sharing dataset. https://www.kaggle.com/datasets/hmavrodiev/london-bike-sharing-dataset. Powered by TfL Open Data. Contains OS data © Crown copyright and database rights 2016 and Geomni UK Map data © and database rights [2019].
"""
    (report/"research_report.md").write_text(md)
    # Report-only plots generated directly from the checked aggregate tables.
    chart_dir=report/"charts";chart_dir.mkdir(exist_ok=True)
    fig,ax=plt.subplots(figsize=(6.6,2.6))
    methods=["fixed_cqr","rolling_cqr_24","rolling_cqr_72","rolling_cqr_168","rolling_cqr_336","rolling_cqr_720"]
    ax.plot([0,24,72,168,336,720],[p(m,"coverage") for m in methods],"o-")
    ax.axhline(.9,color="gray",ls="--")
    ax.set(xlabel="Window W (0 = fixed)",ylabel="Coverage",title="London: common 3,323 targets")
    fig.tight_layout();fig.savefig(chart_dir/"london_coverage.png",dpi=170);plt.close(fig)
    fig,ax=plt.subplots(figsize=(6.6,2.6))
    ws=[24,72,168,336,720]
    for scenario,strength in (("abrupt_location","1.0"),("variance","1.5"),("covariate","1.0")):
        y=[float(next(r["mean"] for r in simulation if r["scenario"]==scenario and r["strength"]==strength
            and r["segment"]=="post" and r["metric"]=="coverage" and r["method"]==f"rolling_cqr_{w}")) for w in ws]
        ax.plot(ws,y,"o-",label=f"{scenario} {strength}")
    ax.axhline(.9,color="gray",ls="--");ax.set(xlabel="W eligible scores",ylabel="Post-change coverage",
        title="Synthetic: 100 independent replicates")
    ax.legend(fontsize=8);fig.tight_layout();fig.savefig(chart_dir/"simulation_coverage.png",dpi=170);plt.close(fig)
    # Six deliberately scoped pages. References are on page 6, not omitted.
    pdf=report/"research_report.pdf"
    doc=SimpleDocTemplate(str(pdf),pagesize=(612,792),leftMargin=48,rightMargin=48,topMargin=43,bottomMargin=43)
    styles=getSampleStyleSheet()
    styles.add(ParagraphStyle(name="TitleCustom",parent=styles["Title"],fontSize=16,leading=20,spaceAfter=16))
    styles.add(ParagraphStyle(name="BodyCustom",parent=styles["BodyText"],fontSize=9.2,leading=13,spaceAfter=8))
    styles.add(ParagraphStyle(name="HeadCustom",parent=styles["Heading2"],fontSize=12,leading=15,spaceBefore=9,spaceAfter=8))
    styles.add(ParagraphStyle(name="CaptionCustom",parent=styles["BodyText"],fontSize=8,leading=11,spaceAfter=10))
    P=lambda x:Paragraph(x,styles["BodyCustom"])
    H=lambda x:Paragraph(x,styles["HeadCustom"])
    story=[]
    def page():story.append(PageBreak())
    def table(headers,rows,widths=None):
        data=[[Paragraph(str(c),styles["CaptionCustom"]) for c in headers]]+[[Paragraph(str(c),styles["CaptionCustom"]) for c in row] for row in rows]
        t=Table(data,colWidths=widths,repeatRows=1,hAlign="LEFT")
        t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#e7edf4")),
            ("LINEBELOW",(0,0),(-1,0),.8,colors.black),("LINEBELOW",(0,-1),(-1,-1),.8,colors.black),
            ("VALIGN",(0,0),(-1,-1),"TOP"),("BOTTOMPADDING",(0,0),(-1,-1),6)]))
        story.append(t);story.append(Spacer(1,10))
    story.append(Paragraph("Calibration Window Length and Prediction Reliability under Temporal Distribution Shift",styles["TitleCustom"]))
    story.append(P("<b>A conformalized quantile regression study of London bike-sharing demand</b>"))
    story.append(H("Abstract"))
    story.append(P(f"We study how calibration-window length affects prediction intervals for recorded-clock London bike-share demand. A documented Phase 4 quantile-boosting recipe was reconstructed, and signed CQR was implemented independently. Exchangeable synthetic rank checks, 17 shift scenarios with 100 independent replicates each, and 3,323 common retrospective London test forecasts compare fixed, expanding and five rolling score windows. Under a synthetic abrupt location shift of strength 1, post-change fixed CQR covered {fixed:.2%} and rolling W=168 covered {roll:.2%}. In London, the corresponding rates were {p('fixed_cqr','coverage'):.2%} and {p('rolling_cqr_168','coverage'):.2%}. The original serialized quantile model could not be compared byte-for-byte. Timezone, label release and prior test exposure limit operational and inferential claims."))
    story.append(H("1. Introduction and research question"))
    story.append(P("A point demand forecast does not show how far actual rentals may vary. Quantile regressors can adapt interval width to the inputs, while conformal calibration adjusts those intervals using held-out scores [1]. The question here is how much recent score history to use when demand patterns evolve. We reproduce the CQR mechanism and study its score-window policy; this is an empirical extension on another dataset, not a new theorem or a reproduction of the original papers' experiments."))
    story.append(P("The 2021 adaptive conformal inference paper [2] motivates online shift research. The fixed-length rolling score history studied here does not update the nominal alpha as ACI does. The quantitative comparisons are descriptive, especially for the dependent real stream."))
    page()
    story.append(H("2. London data and forecasting contract"))
    story.append(P("The supplied 17,414-row dataset aggregates TfL rental starts by hour and joins weather and holidays [3]. Development ends before 17 March 2016, formal calibration before 10 August 2016, and test before 4 January 2017. Raw, cleaned and split SHA-256 values match the inherited Phase 2 records. Thirty non-unit recorded-clock transitions and 130 apparent missing labels are audited; the timezone, daylight-saving semantics and exact interval labeling remain unresolved."))
    story.append(P("The inherited forecast proxy issues at recorded key t−1 and assumes the previous completed count is immediately available. Exact-key count lags 1, 24 and 168, a complete prior-24 mean, and cyclic calendar terms are used. Neither the target count nor target-hour observed weather is an input. Missing exact history excludes a forecast for structural reasons. The quantile recipe uses separate gradient-boosted regressors at 0.05/0.50/0.95 with 200 trees, rate .05, depth 3 and minimum leaf 20. Quantiles are sorted and clipped at zero. The point comparator is the Phase 3 boost_80_2 model."))
    table(["Phase / population","n","Finding"],[["Phase 3 development OOF","1,952","Selected point model by development MAE"],
        ["Rebuilt Phase 4 development OOF","1,952","Width 543.55; interval score 738.73"],
        ["Formal calibration eligible","3,290","Initial fixed score pool"],
        ["Common retrospective test","3,323","Nine methods on identical targets"]],[205,55,255])
    story.append(P("The earlier Phase 4 report recorded development width 543.55 and score 738.77; the reconstructed score differs by 0.04. The unavailable original serialized model prevents an exact artifact check. The earlier cloud run already examined test outcomes, so the present results are retrospective."))
    page()
    story.append(H("3. Method and rank validation"))
    story.append(P("With frozen ordered endpoints l(x),u(x), the signed score is S=max(l(x)-y,y-u(x)). The rank k=ceil((n+1)(1-alpha)) uses the kth smallest calibration score for alpha=.10; when k>n, the threshold is infinite. Inversion yields [l-Q,u+Q]. A negative Q can shrink or empty the set. For London, intersect with known nonnegative count support. The residual comparator uses |y-f(x)| and the same rank. Closed endpoints count as covered."))
    story.append(P("Exchangeability of calibration and new scores, conditional on the proper-training fit, gives a marginal rank guarantee at least 90% for the split procedure. It does not give conditional coverage for every covariate or a per-hour guarantee after serial dependence and shift. We represent empty/full sets explicitly and compute the interval score only for finite nonempty intervals."))
    table(["Calibration n","Replicates","Exact rank","Observed coverage"],[
        ["8","5,000","100.00% (full)","100.00%"],["9","5,000","90.00%","90.40%"],
        ["24","5,000","92.00%","91.54%"],["24","50,000","92.00%","91.844%"],
        ["100","5,000","90.10%","90.52%"]],[120,110,130,155])
    story.append(P("The n=24 estimate at 50,000 repetitions has an approximate 95% Monte Carlo interval 91.604–92.084%, including the exact 92% rank value. Each replicate has a fresh calibration set and exactly one independent new target. The smaller run's below-rank point estimate is ordinary simulation variation."))
    page()
    story.append(H("4. Controlled synthetic shifts"))
    story.append(P("The DGP combines a seasonal mean, known covariate, heteroskedastic scale and stationary standardized AR(1) innovation. Fixed analytic 5% and 95% base quantiles describe the unshifted independent-error rule, without access to post-change parameters. The design has 1,440 initial calibration and 2,880 test steps, with an onset at test offset 720. Seventeen cases vary abrupt/gradual location, scale, covariates, serial dependence and a combined shift. One hundred independent replicates per case pair the nine methods on identical generated observations."))
    story.append(Image(str(chart_dir/"simulation_coverage.png"),width=490,height=193))
    story.append(Paragraph("Figure 1. Post-change synthetic coverage by eligible-score window; 100 independent replicates per case. The dashed line is nominal 90%.",styles["CaptionCustom"]))
    table(["Abrupt shift, post plateau","Coverage","Mean width","Interval score"],[
        ["Fixed CQR",f"{fixed:.2%}",f"{sim('fixed_cqr','mean_width'):.2f}",f"{sim('fixed_cqr','mean_interval_score'):.2f}"],
        ["Rolling W=168",f"{roll:.2%}",f"{sim('rolling_cqr_168','mean_width'):.2f}",f"{sim('rolling_cqr_168','mean_interval_score'):.2f}"]],[235,95,90,95])
    story.append(P("The recent window adapts in this scenario, with wider sets and lower interval score. Covariate and dependence scenarios can behave differently. Monte Carlo t intervals in the supplementary table use independent replicate summaries; they do not describe a confidence interval for London."))
    page()
    story.append(H("5. Retrospective London evaluation"))
    story.append(P("The common population contains 3,323 test targets, with 3,290 initial eligible calibration scores. Frozen model parameters are unchanged during test. Previously released test outcomes may update lag features and expanding/rolling histories. The full W score requirement is met for each tested window. No empty, full or unavailable sets occur on this population."))
    chosen=["raw_qr","fixed_residual","fixed_cqr","expanding_cqr","rolling_cqr_24","rolling_cqr_168","rolling_cqr_720"]
    table(["Method","Coverage","Width (rentals)","Interval score"],[
        [m.replace("rolling_cqr_","W="),f"{p(m,'coverage'):.2%}",f"{p(m,'mean_width'):.2f}",f"{p(m,'mean_interval_score'):.2f}"] for m in chosen],[205,95,105,110])
    story.append(Image(str(chart_dir/"london_coverage.png"),width=490,height=193))
    story.append(Paragraph("Figure 2. Fixed and rolling CQR coverage on the same 3,323 recorded-clock test targets. W=168 was prespecified as an operational reference.",styles["CaptionCustom"]))
    story.append(P("W=24 is wider and has higher coverage; W=720 is narrower and falls below 90%. The W=168 reference is closer to nominal than fixed CQR, but has slightly greater width and interval score. These are trade-offs, not a test-selected best W. Two prespecified low-coverage episodes occur in September and December 2016; they do not identify a unique shift mechanism."))
    page()
    story.append(H("6. Discussion, limitations and conclusion"))
    story.append(P("The abrupt synthetic location change illustrates a plausible stale-score mechanism and a recency-versus-width trade-off. The London difference is smaller and depends on the criterion: fixed CQR covered more than the W=168 reference, while the latter was closer to 90% coverage. No window is universally optimal across scenarios or metrics. The London sequence alone cannot identify a causal shift, and synthetic Monte Carlo intervals do not transfer to dependent real observations."))
    story.append(P("This study is conditioned on the inherited immediate-release, one-recorded-step proxy. The publisher did not establish timezone, daylight-saving handling, observation-interval meaning or real label-release latency. Prior full-period EDA may have exposed test labels and an earlier cloud evaluation certainly did; the empirical analysis is retrospective. The original serialized Phase 4 model was inaccessible. The documented recipe was refitted with matching input hashes and scikit-learn version, but byte identity and exact earlier test figures cannot be claimed."))
    story.append(P("A genuinely unused future stream, verified origin-time feature availability and release timestamps, and independent reproduction of the original quantile model are sensible next steps. The present results support a reproducible empirical comparison of calibration histories under explicitly bounded assumptions, without a new distribution-free time-series coverage guarantee."))
    story.append(H("References and dataset attribution"))
    refs=[
        "[1] Romano, Y., Patterson, E., and Candès, E. J. (2019). Conformalized Quantile Regression. NeurIPS 32. proceedings.neurips.cc/paper/2019/hash/5103c3584b063c431bd1268e9b5e76fb-Abstract.html",
        "[2] Gibbs, I., and Candès, E. (2021). Adaptive Conformal Inference Under Distribution Shift. NeurIPS 34. proceedings.neurips.cc/paper_files/paper/2021/hash/0d441de75945e5acbc865406fc9a2559-Abstract.html",
        "[3] Mavrodiev, H. London bike sharing dataset. kaggle.com/datasets/hmavrodiev/london-bike-sharing-dataset. Powered by TfL Open Data. Contains OS data © Crown copyright and database rights 2016 and Geomni UK Map data © and database rights [2019]."
    ]
    for ref in refs:story.append(P(ref))
    def footer(canvas,document):
        canvas.setFont("Helvetica",8)
        canvas.drawRightString(563,25,f"{document.page}")
    doc.build(story,onFirstPage=footer,onLaterPages=footer)
    print(pdf)

if __name__=="__main__":run(Path.cwd())
