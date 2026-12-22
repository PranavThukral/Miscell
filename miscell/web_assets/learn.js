"use strict";

const el = id => document.getElementById(id);
const write = (id, value) => { el(id).textContent = value; };
const local = location.protocol === "file:";
const portable = document.querySelector('script[src="miscell/web_assets/learn.js"]');
el(local ? (portable ? "portable" : "repo") : "running").hidden = false;
el("home").hidden = local;

function example(copied) {
  el("single").setAttribute("aria-pressed", String(!copied));
  el("copied").setAttribute("aria-pressed", String(copied));
  for (const r of [3, 5]) write("h" + r, "=F" + r + (copied ? "+" : "-") + "G" + r);
  write("clue", copied
    ? "All seven rows now add. H4 still shows 4,600. The annual change in H8 jumps from 5,600 to 323,600."
    : "All six other rows subtract. H4 adds zero. Both signs give 4,600 today.");
  write("decision", copied
    ? "H4 slips through both the cell model (0.0173) and the graph model (0.0033). The operator model suggests subtraction for all seven rows."
    : "The cell model (0.9976) and graph model (0.9991) both flag H4. The operator model skips this mixed column.");
}
el("single").onclick = () => example(false);
el("copied").onclick = () => example(true);
example(false);

// This tiny logistic regression is independent of the frozen workbook models.
let w = 0, b = 0, steps = 0;
const sigmoid = z => 1 / (1 + Math.exp(-z));
const loss = () => (Math.log1p(Math.exp(-w - b)) + Math.log1p(Math.exp(b))) / 2;
const fmt = x => x.toFixed(3);
function train(n) {
  if (!n) w = b = steps = 0;
  const before = loss();
  for (let i = 0; i < n; i++) {
    const positiveError = sigmoid(w + b) - 1;
    const negativeError = sigmoid(b);
    w -= positiveError / 2;
    b -= (positiveError + negativeError) / 2;
    steps++;
  }
  write("yes", fmt(sigmoid(w + b)));
  write("no", fmt(sigmoid(b)));
  write("math", "Weight " + fmt(w) + "  ·  Bias " + fmt(b));
  write("progress", "Step " + steps + "  ·  Average loss " + loss().toFixed(5));
  write("change", !steps ? "Both rows start with the same guess. Predict which score will rise."
    : "Loss before this click was " + before.toFixed(5) + ". " + (steps === 1
      ? "The two errors canceled for the bias, so only the weight moved."
      : "Both guesses move toward their labels. Try a row with the usual sign but the wrong answer."));
}
el("step").onclick = () => train(1);
el("ten").onclick = () => train(10);
el("reset").onclick = () => train(0);
train(0);

// Full-precision top scores for OneError. Every remaining score is below the slider minimum.
function cutoff(value) {
  el("cut").value = value;
  write("threshold", fmt(value));
  const hit = value <= 0.9976376384559816;
  const extra = value <= 0.9870902972960879;
  write("flags", extra ? "H4 and G8 flagged" : hit ? "Only H4 flagged" : "No flags. H4 was missed.");
  write("metrics", "Precision " + (extra ? "50%" : hit ? "100%" : "undefined") +
    "  ·  Recall " + (hit ? "100%" : "0%"));
}
el("cut").oninput = event => cutoff(Number(event.target.value));
el("original").onclick = () => cutoff(0.483);
el("strict").onclick = () => cutoff(0.99);
el("none").onclick = () => cutoff(1);
cutoff(0.483);
