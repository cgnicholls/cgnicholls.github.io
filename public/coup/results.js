// Data files for the solver, and the text of the Strength and How it works pages.
window.FILES={"wasm": "solver.txt", "values": ["values-1.txt", "values-2.txt", "values-3.txt"], "bytes": 7200356, "version": "19e4f95bc7"};
// Text and results for the Strength and How it works pages.
const RES = {
 "intro": "There are two different questions. How often does it beat ordinary strategies? And how much could an opponent win who knows its exact mixed strategy?",
 "key": [
  [
   "52 : 48",
   "The game itself: the edge for whoever starts, when both sides play well"
  ],
  [
   "2.1 points",
   "Winning chance gained by an opponent who knows the Mask's strategy to the last decimal"
  ],
  [
   "5.3 points",
   "The same for the first version, before it learned to judge positions with a neural network"
  ]
 ],
 "keyNote": "Solved exactly would mean zero. This exploiter knows how the Mask mixes its play and how it will re-think after anything that happens, and follows its best line to the end of the game. No human could do that. The figure is a lower bound: lines rarer than about 3 in 10,000 are not followed.",
 "bots": [
  [
   "Always steals",
   82,
   "Captain every turn, true or not"
  ],
  [
   "Random",
   82,
   "Any legal move, blindly"
  ],
  [
   "Assassin rush",
   82,
   "Assassinates at 3 coins, always claims Contessa"
  ],
  [
   "Compulsive liar",
   81,
   "Claims whatever helps most, blocks everything"
  ],
  [
   "Always claims Duke",
   69,
   "Tax until it can Coup"
  ],
  [
   "Card counter",
   67,
   "Bluffs a third of the time, challenges unlikely claims"
  ],
  [
   "Honest",
   67,
   "Never bluffs, never challenges"
  ],
  [
   "Honest, challenges everything",
   61,
   "Never bluffs, but never believes you"
  ]
 ],
 "botsNote": "2,000 games each, give or take 2 points.",
 "honest": "An equilibrium strategy guarantees it cannot be beaten in the long run. It does not try to guess your habits, so it only collects what mistakes hand over. Never bluffing is a mild mistake: the Mask keeps challenging and bluffing at the rates that keep a perfect player in check, not the rates that would punish an honest one hardest.",
 "ladderIntro": "What the same exploiter won from each stage of the work.",
 "ladder": [
  [
   "First version",
   5.3,
   "A table of 680,000 positions, and search a few turns ahead"
  ],
  [
   "A neural network instead of the table",
   4.1,
   "Trained by self-play, and asked 100 times a turn"
  ],
  [
   "Promises averaged over the search",
   3.4,
   "Rather than taken from its last round"
  ],
  [
   "Promises that shift together",
   2.7,
   "When the network was too hopeful about all of them"
  ],
  [
   "Three networks, averaged",
   2.1,
   "And more self-play. This is the version you play here"
  ]
 ],
 "ladderMax": 6,
 "ladderNote": "Averages over a few search lengths, except for the first version; give or take 0.1.",
 "learned": "Solving a whole game of Coup in one go is far out of reach, so the Mask learned to judge positions instead. It played itself for two hours, out of about three and a half hours of training in all, and solved about nine million positions, each for one turn, writing down what every hand turned out to be worth. Small neural networks learned to predict those numbers from the public facts and from how likely each hand is. Better predictions made the next round of solving better, and so on.",
 "asking": "In an early test, asking only about ten times a turn made it twice as easy to exploit.",
 "limits": "This is a close approximation, not a proof. The networks are still a little wrong about most positions, and a perfect opponent could collect those errors turn after turn. The Mask also forgets which two cards it put back after an Exchange, and assumes you always show a card that wins a challenge."
};
const bar = (n, sub, v, max, txt, cls = '', c = '') => `<div class="${cls}"><b>${n}</b><b>${txt}</b><i style="--w:${100 * v / max}%${c ? ';--c:' + c : ''}"></i>${sub ? `<span class="note">${sub}</span>` : ''}</div>`;
window.PAGES = {
strength: `<h1>How strong is the Mask?</h1>
<p>${RES.intro}</p>
<div class="key">${RES.key.map(k => `<div><span class="big">${k[0]}</span>${k[1]}</div>`).join('')}</div>
<p>${RES.keyNote}</p>
<h2>Against simple strategies</h2>
<p>Share of games the Mask won, half of them moving first. The line marks 50%.</p>
<div class="rows">${RES.bots.map(b => bar(b[0], b[2], b[1], 100, b[1].toFixed(0) + '%', 'half')).join('')}</div>
<p class="note">${RES.botsNote}</p>
<h2>Why not more against an honest player?</h2>
<p>${RES.honest}</p>
<h2>What made it hard to exploit</h2>
<p>${RES.ladderIntro}</p>
<div class="rows">${RES.ladder.map(l => bar(l[0], l[2], l[1], RES.ladderMax, l[1].toFixed(1) + ' pts', '', 'var(--red)')).join('')}</div>
<p class="note">${RES.ladderNote}</p>`,
how: `<h1>How the Mask thinks</h1>
<p>Claude, Anthropic’s AI model, built the Mask, the program you play here. This is the short version. The full story, with charts, is in <a href="../posts/solving-coup/">Teaching a computer to bluff</a>.</p>
<p>Coup has hidden cards, so there is rarely one right move, only a right <b>mixture</b>. Bluff too little and you are predictable; bluff too much and you get challenged. The solver looks for a <b>Nash equilibrium</b>: a mixture nobody can profit from, even if they know it exactly.</p>
<h2>Learning from regret</h2>
<p>The method is counterfactual regret minimisation (CFR). The solver plays itself, and after every round asks, for each decision and each hand it could have held, how much better every other choice would have done. Next round it favours the choices it regrets skipping. The average of all those rounds approaches equilibrium.</p>
<h2>Learning what a position is worth</h2>
<p>${RES.learned}</p>
<h2>Thinking at the table</h2>
<p>On every turn the Mask solves the rest of that turn from scratch, in your browser, for every hand either of you could hold. It tracks exactly how likely it would have played this way with each hand, because that is what a perfect opponent would infer.</p>
<p>Where the turn ends, it asks the networks what each hand is worth from there. As its plan shifts, so does what you could read from its moves, so it asks again after every second round, about 100 times a turn. ${RES.asking}</p>
<h2>Keeping its promises</h2>
<p>Re-solving each turn sounds harmless, but done naively it made an early version three times easier to exploit in one-card endgames. A bluffing game can have many equilibria, and hopping between them leaks value. The cure comes from the poker programs DeepStack and Libratus: each new plan must give no hand of yours more than the last plan promised it.</p>
<p>Those promises come from the networks, so they are never quite right, and trying to keep a promise that is too low costs more than it saves. Two changes helped most. A promise is now the average over the whole search, not the network's last word. And when the promises cannot all be kept, they all shift by the same amount.</p>
<h2>What it leaves out</h2>
<p>${RES.limits}</p>
<h2>Where to learn more</h2>
<ul>
<li><a href="https://modelai.gettysburg.edu/2013/cfr/">An Introduction to Counterfactual Regret Minimization</a>, Neller and Lanctot. Start here: it builds from rock-paper-scissors to a small bluffing game, with code.</li>
<li><a href="https://arxiv.org/abs/1705.02955">Safe and Nested Subgame Solving</a>, Brown and Sandholm. Why re-solving can go wrong, and how Libratus fixed it.</li>
<li><a href="https://arxiv.org/abs/1701.01724">DeepStack</a>, Moravčík and others. Re-solving at every decision, with learned values where the search stops.</li>
<li><a href="https://arxiv.org/abs/2007.13544">ReBeL</a>, Brown and others. Learning those values by self-play over what both players may hold. The Mask follows this recipe.</li>
</ul>`,
};
