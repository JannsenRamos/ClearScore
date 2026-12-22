import Scorer from "./components/Scorer";
import Spine from "./components/Spine";
import Reliability from "./components/Reliability";
import { Roc, PrCurve } from "./components/Ranking";
import ThresholdExplorer from "./components/ThresholdExplorer";
import LoanChart from "./components/LoanChart";
import { results as r, pct, num } from "./lib/results";

const MONTHS = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"];
const reportDate = (() => {
  const [y, m, d] = r.generated_at.slice(0, 10).split("-");
  return `${d} ${MONTHS[Number(m) - 1]} ${y}`;
})();

const REPO = "https://github.com/JannsenRamos/ClearScore";

function Band({ no, name, src }: { no: string; name: string; src?: string }) {
  return <h2 className="band"><span className="no">{no}</span>{name}{src && <span className="src">{src}</span>}</h2>;
}

export default function Page() {
  const m = r.metrics;
  const { low, medium } = r.thresholds;
  const near8 = r.reliability.calibrated.reduce((a, b) => (Math.abs(b.pred - 0.08) < Math.abs(a.pred - 0.08) ? b : a));
  const at = r.at_threshold;
  const atFp = at.confusion_matrix.fp / at.confusion_matrix.tp;
  const before = r.before_protected_removal;
  const maxShap = r.drivers[0].mean_abs_shap;
  const totalShap = r.drivers.reduce((a, d) => a + d.mean_abs_shap, 0);
  const bureauShap = r.drivers.filter((d) => d.feature.startsWith("EXT_SOURCE")).reduce((a, d) => a + d.mean_abs_shap, 0);
  const heldOut = `held-out file · n = ${num(r.n)}`;

  return (
    <>
      <header className="masthead">
        <div className="brand">CLEARSCORE<small>MODEL REPORT · CASE STUDY</small></div>
        <div><span className="lbl">Subject</span><span className="typed">LightGBM, calibrated</span></div>
        <div><span className="lbl">File no.</span><span className="typed">{r.model_version}</span></div>
        <div><span className="lbl">Held-out file</span><span className="typed">{num(r.n)} applicants</span></div>
        <div><span className="lbl">Report date</span><span className="typed">{reportDate}</span></div>
      </header>

      <div className="report">
        <Spine footer={<>Data: Kaggle &ldquo;Home Credit Default Risk&rdquo;, rebranded for this project. Not a real lender.</>} />

        <main>
          <div className="opening">
            <div>
              <h1>A credit model that says what it means by 8%.</h1>
              <p className="lede">
                ClearScore estimates the chance that a loan applicant defaults. Every number on this page comes from{" "}
                {num(r.n)} applicants it never saw while training.{" "}
                <span className="hl">Applicants it scored at about {pct(near8.pred, 0)} went on to default {pct(near8.obs)} of the time.</span>
              </p>
              <p className="lede">
                <a href="#score">Pull a report</a> on a real applicant from that held-out file, then read the evidence: calibration, ranking,
                the cost of each cutoff, a defect that was found and fixed, and what the model still gets wrong.
              </p>
              <div className="facts">
                <div><span className="lbl">Calibration error</span><span className="typed">{m.ece_calibrated.toFixed(3)}</span><p>down from {m.ece_raw.toFixed(3)} before calibration</p></div>
                <div><span className="lbl">AUC, held-out</span><span className="typed">{m.auc_calibrated.toFixed(3)}</span><p>how well it ranks risky applicants above safe ones</p></div>
                <div><span className="lbl">Protected attributes</span><span className="typed">none</span><p>gender and family status removed, at a cost of {(before.auc_calibrated - m.auc_calibrated).toFixed(4)} AUC</p></div>
              </div>
            </div>
            <Scorer />
          </div>

          <section className="sec" id="calibration" aria-labelledby="calibration-h">
            <div id="calibration-h"><Band no="02" name="Calibration" src={heldOut} /></div>
            <div className="sec-body">
              <div className="prose">
                <p className="claim">Its probabilities match what actually happened.</p>
                <p>
                  The raw LightGBM model was trained with balanced class weights, which helps it learn the rare default
                  cases but inflates its probabilities: on the held-out applicants it predicted defaults at four to five
                  times the real rate of {pct(r.default_rate)}.
                </p>
                <p>
                  Platt scaling, fitted on a separate 20% calibration split, maps those scores back to real rates.
                  That matters because the tiers act on the number itself: an applicant at {pct(low, 0)} is auto-approved,
                  one at {pct(medium, 2)} goes to a person.
                </p>
                <table className="ledger" style={{ marginTop: 22 }}>
                  <thead><tr><th>Tier</th><th className="r">Applicants</th><th className="r">Predicted</th><th className="r">Defaulted</th></tr></thead>
                  <tbody>
                    {r.tiers.map((t) => (
                      <tr key={t.tier}><td>{t.tier}</td><td className="r">{num(t.n)}</td><td className="r">{pct(t.mean_pred)}</td><td className="r">{pct(t.default_rate)}</td></tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <figure className="exhibit">
                <figcaption className="cap"><span className="lbl">Exhibit 2 · Predicted vs. actual</span><span className="typed">20 equal-size groups</span></figcaption>
                <Reliability />
                <p className="takeaway"><span className="hl">Calibrated, predictions are off by {(m.ece_calibrated * 100).toFixed(1)} points on average. Raw, they were off by {(m.ece_raw * 100).toFixed(1)}.</span></p>
                <p className="source">Expected calibration error, 10 bins. Brier score {m.brier_raw.toFixed(4)} raw → {m.brier_calibrated.toFixed(4)} calibrated.</p>
                <details className="numbers">
                  <summary>Show the numbers</summary>
                  <div className="scroll">
                    <table className="ledger">
                      <thead><tr><th>Group</th><th className="r">Applicants</th><th className="r">Calibrated predicted</th><th className="r">Defaulted</th></tr></thead>
                      <tbody>{r.reliability.calibrated.map((b, i) => (<tr key={i}><td>{i + 1}</td><td className="r">{num(b.n)}</td><td className="r">{pct(b.pred)}</td><td className="r">{pct(b.obs)}</td></tr>))}</tbody>
                    </table>
                  </div>
                </details>
              </figure>
            </div>
          </section>

          <section className="sec" id="ranking" aria-labelledby="ranking-h">
            <div id="ranking-h"><Band no="03" name="Ranking" src={heldOut} /></div>
            <div className="sec-body stack">
              <div className="prose">
                <p className="claim">It puts the defaulter ahead {pct(m.auc_calibrated)} of the time.</p>
                <p>
                  Take one applicant who defaulted and one who repaid, at random. In {pct(m.auc_calibrated)} of such
                  pairs the model gives the defaulter the higher score: that is what an AUC of {m.auc_calibrated.toFixed(3)} means.
                </p>
                <p>
                  Calibration doesn&rsquo;t change this ranking; it only changes what the scores mean. Public solutions to
                  the same Kaggle competition reach about 0.79–0.80 with heavy feature engineering and ensembles of
                  models. This is one model, kept simple on purpose.
                </p>
              </div>
              <figure className="exhibit">
                <figcaption className="cap"><span className="lbl">Exhibit 3 · Ranking curves</span><span className="typed">hover to read a cutoff</span></figcaption>
                <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(200px, 1fr))", gap: 24 }}>
                  <div className="chart-scroll"><Roc /></div>
                  <div className="chart-scroll"><PrCurve /></div>
                </div>
                <p className="takeaway"><span className="hl">Default is rare ({pct(r.default_rate)}), so even a good ranking flags many good payers along with each defaulter.</span></p>
                <p className="source">Left: ROC curve, AUC {m.auc_calibrated.toFixed(4)}. Right: precision–recall curve.</p>
              </figure>
            </div>
          </section>

          <section className="sec" id="threshold" aria-labelledby="threshold-h">
            <div id="threshold-h"><Band no="04" name="Threshold" src={heldOut} /></div>
            <div className="sec-body stack">
              <div className="prose">
                <p className="claim">Where to draw the line is a business choice. This is what each choice costs.</p>
                <p>
                  Drag the cutoff. Lower, it catches more defaulters but flags more people who would have repaid.
                  Higher, it flags fewer people but misses more defaults.
                </p>
                <p>
                  The cutoff for the High tier, {pct(medium, 2)}, is where the F1 score peaks on the held-out set. There
                  it catches <strong>{pct(at.recall)}</strong> of defaulters, and <strong>{pct(at.precision)}</strong> of the
                  people it flags do default: about {atFp.toFixed(1)} good payers flagged for each defaulter caught.
                  That&rsquo;s why the tier just below it, Medium ({pct(low, 0)}–{pct(medium, 2)}), sends applicants to
                  a person instead of rejecting them.
                </p>
              </div>
              <figure className="exhibit">
                <figcaption className="cap"><span className="lbl">Exhibit 4 · Cutoff explorer</span><span className="typed">{num(r.n)} applicants</span></figcaption>
                <ThresholdExplorer />
                <p className="source">Bars are drawn to scale within each group. Cutoffs from 1% to 50%, in steps of 0.25 points, plus the three tier boundaries.</p>
              </figure>
            </div>
          </section>

          <section className="sec" id="loan" aria-labelledby="loan-h">
            <div id="loan-h"><Band no="05" name="Loan amount" src={`held-out file #${r.monotonic.row_id}`} /></div>
            <div className="sec-body">
              <div className="prose">
                <p className="claim">A bigger loan never makes an applicant look safer.</p>
                <p>
                  An earlier version had a real defect: for an applicant with a poor bureau score, asking for a
                  <em> bigger</em> loan made them score as <em>safer</em>. It had no explicit loan-to-income feature and
                  was guessing one from raw amounts, badly, where training data was sparse.
                </p>
                <p>The fix took five training rounds:</p>
                <ul>
                  <li>Added loan-to-income, repayment-to-income and loan-to-price ratios.</li>
                  <li>Constrained them, and every raw amount that feeds them, to only push risk up (LightGBM monotone constraints).</li>
                  <li>Dropped a repayment-to-loan ratio whose direction wasn&rsquo;t clear-cut; it kept fighting the other constraints.</li>
                  <li>Locked the behaviour in with regression tests that sweep the loan amount.</li>
                </ul>
                <p>Overall AUC went from 0.7684 to 0.7785 along the way.</p>
              </div>
              <figure className="exhibit">
                <figcaption className="cap"><span className="lbl">Exhibit 5 · Risk as the loan grows</span><span className="typed">one applicant, three bureau scores</span></figcaption>
                <LoanChart />
                <p className="takeaway"><span className="hl">Every line only rises: the same applicant asking for more never scores lower.</span></p>
                <p className="source">The borderline applicant from section 01, with both bureau scores set to each level. Repayment and goods price scale with the loan.</p>
              </figure>
            </div>
          </section>

          <section className="sec" id="drivers" aria-labelledby="drivers-h">
            <div id="drivers-h"><Band no="06" name="What drives it" src="5,000 held-out applicants" /></div>
            <div className="sec-body">
              <div className="prose">
                <p className="claim">The credit bureau scores do most of the work.</p>
                <p>
                  Across 5,000 held-out applicants, the three external bureau scores move the prediction more than
                  anything else, followed by payment history (late instalments, past refusals) and how the loan
                  compares to the purchase.
                </p>
                <p>
                  The same SHAP values explain each individual decision in section 01, converted there to percentage
                  points of default probability so a reviewer can read them.
                </p>
              </div>
              <figure className="exhibit">
                <figcaption className="cap"><span className="lbl">Exhibit 6 · Average influence</span><span className="typed">mean |SHAP|, log-odds</span></figcaption>
                <ul className="drivers">
                  {r.drivers.map((d) => (
                    <li key={d.feature}>
                      <span>{d.label}</span>
                      <span className="track" aria-hidden="true"><i style={{ width: `${(d.mean_abs_shap / maxShap) * 100}%` }} /></span>
                      <span className="dir">
                        <span className="typed">{d.mean_abs_shap.toFixed(3)}</span>{" "}
                        {d.categorical ? "" : d.direction === "higher_raises" ? "· more → riskier" : d.direction === "higher_lowers" ? "· more → safer" : "· mixed"}
                      </span>
                    </li>
                  ))}
                </ul>
                <p className="takeaway"><span className="hl">The three bureau scores carry {pct(bureauShap / totalShap, 0)} of the influence of these twelve factors.</span></p>
                <p className="source">Mean absolute SHAP value from the raw LightGBM model, before calibration.</p>
              </figure>
            </div>
          </section>

          <section className="sec" id="fairness" aria-labelledby="fairness-h">
            <div id="fairness-h"><Band no="07" name="Fairness" src={heldOut} /></div>
            <div className="sec-body">
              <div className="prose">
                <p className="claim">Gender and family status are never inputs.</p>
                <p>
                  Both are protected characteristics under fair-lending rules such as the US Equal Credit Opportunity Act.
                  They were removed and the model retrained; the live API still accepts them so older clients don&rsquo;t
                  break, and ignores them.
                </p>
                <p>
                  Dropping the columns doesn&rsquo;t by itself make outcomes fair: other features can stand in for them.
                  <strong> Not done yet:</strong> comparing approval and false-flag rates by group on the held-out set.
                </p>
              </div>
              <figure className="exhibit">
                <figcaption className="cap"><span className="lbl">Exhibit 7 · Cost of removing them</span><span className="typed">same held-out file</span></figcaption>
                <table className="ledger">
                  <thead><tr><th>Measure</th><th className="r">With them</th><th className="r">Without</th></tr></thead>
                  <tbody>
                    <tr><td>AUC</td><td className="r">{before.auc_calibrated.toFixed(4)}</td><td className="r">{m.auc_calibrated.toFixed(4)}</td></tr>
                    <tr><td>Brier score (calibrated)</td><td className="r">{before.brier_calibrated.toFixed(4)}</td><td className="r">{m.brier_calibrated.toFixed(4)}</td></tr>
                    <tr><td>Calibration error</td><td className="r">{before.ece_calibrated.toFixed(4)}</td><td className="r">{m.ece_calibrated.toFixed(4)}</td></tr>
                    <tr><td>Best-F1 cutoff</td><td className="r">{pct(before.f1_threshold, 2)}</td><td className="r">{pct(medium, 2)}</td></tr>
                  </tbody>
                </table>
                <p className="takeaway"><span className="hl">Removing them cost {(before.auc_calibrated - m.auc_calibrated).toFixed(4)} AUC.</span></p>
              </figure>
            </div>
          </section>

          <section className="sec" id="method" aria-labelledby="method-h">
            <div id="method-h"><Band no="08" name="Method & limits" /></div>
            <div className="sec-body">
              <div className="prose">
                <p className="claim">How it was built</p>
                <ul>
                  <li>Kaggle &ldquo;Home Credit Default Risk&rdquo;: 307,511 applications plus six history tables (bureau, previous applications, instalments, card balances, point-of-sale loans), aggregated to 178 features.</li>
                  <li>Stratified 60 / 20 / 20 split: train, calibration, held-out test. The test file was used for neither training nor calibration.</li>
                  <li>LightGBM with balanced class weights; hyperparameters by randomized search on the training split only, scored by AUC.</li>
                  <li>Monotone constraints on loan, repayment and bureau features; Platt scaling on the calibration split.</li>
                  <li>SHAP TreeExplainer for every decision; a FastAPI service and 33 tests, including a held-out quality gate.</li>
                </ul>
              </div>
              <div className="prose">
                <p className="claim">What it still gets wrong</p>
                <ul>
                  <li><strong>Precision is low.</strong> At the chosen cutoff, {pct(at.precision, 0)} of flagged applicants default. That&rsquo;s inherent to an {pct(r.default_rate)} base rate at this recall, but it means a lot of manual review.</li>
                  <li><strong>Ranking has headroom.</strong> AUC {m.auc_calibrated.toFixed(3)} against roughly 0.79–0.80 for heavily ensembled solutions.</li>
                  <li><strong>No group fairness audit yet</strong> (section 07).</li>
                  <li><strong>One dataset, one period.</strong> No test on a later time window, so drift is unmeasured.</li>
                  <li><strong>The live demo edits six fields.</strong> The rest of each applicant&rsquo;s 178 features come from their real held-out record.</li>
                </ul>
              </div>
            </div>
          </section>

          <footer className="closing">
            <div><span className="end">END OF REPORT</span><p>File no. <span className="typed">{r.model_version}</span> · {reportDate}</p></div>
            <div><span className="lbl">Source and method</span><p><a href={REPO}>github.com/JannsenRamos/ClearScore</a>: code, tests and the full validation write-up.</p></div>
            <div><span className="lbl">Data</span><p>Kaggle &ldquo;Home Credit Default Risk&rdquo;, rebranded for this project. Amounts are in the dataset&rsquo;s own currency. Not a real lender or real customers.</p></div>
          </footer>
        </main>
      </div>
    </>
  );
}
