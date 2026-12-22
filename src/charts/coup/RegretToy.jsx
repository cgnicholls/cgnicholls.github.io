import { Chart } from '../Chart.jsx';

const RegretToy = () => (
  <Chart sources={{ rules: [{ duke: 0.333333, quiet: 1, claim: 3, caught: 5, rounds: 1000 }] }}>
    {({ rules, datum }) => {
      const g = rules.at(0),
        p = g.duke,
        N = g.rounds;
      let qu = 0,
        bl = 0,
        al = 0,
        ch = 0,
        sumB = 0,
        sumC = 0;
      const pts = Array.from({ length: N }, (_, i) => {
        const qp = Math.max(qu, 0),
          bp = Math.max(bl, 0),
          ap = Math.max(al, 0),
          cp = Math.max(ch, 0);
        const bluff = qp + bp > 0 ? bp / (qp + bp) : 0.5,
          doubt = ap + cp > 0 ? cp / (ap + cp) : 0.5;
        sumB += bluff;
        sumC += doubt;
        const eb = (1 - doubt) * g.claim - doubt * g.caught,
          v = (1 - bluff) * g.quiet + bluff * eb;
        qu += (1 - p) * (g.quiet - v);
        bl += (1 - p) * (eb - v);
        const la = -g.claim * (p + (1 - p) * bluff),
          lc = -g.caught * (p - (1 - p) * bluff),
          w = (1 - doubt) * la + doubt * lc;
        al += la - w;
        ch += lc - w;
        return { t: i + 1, bluff, doubt, avgB: sumB / (i + 1), avgC: sumC / (i + 1) };
      });
      const exactC = (g.claim - g.quiet) / (g.claim + g.caught),
        exactB = (p * (g.caught - g.claim)) / ((1 - p) * (g.claim + g.caught));
      const left = 56,
        right = 444,
        H = 104,
        baseA = 212,
        baseB = 366;
      const x = (t) => left + ((t - 1) / (N - 1)) * (right - left);
      const val = (d, k) =>
        k === 'bluff' ? d.bluff : k === 'doubt' ? d.doubt : k === 'avgB' ? d.avgB : d.avgC;
      const path = (k, base) =>
        pts
          .map((d, i) => `${i ? 'L' : 'M'}${x(d.t).toFixed(1)} ${(base - val(d, k) * H).toFixed(1)}`)
          .join('');
      const pct = (v) => `${Math.round(v * 1000) / 10}%`;
      const ink = 'var(--c-text-primary)',
        quiet = 'var(--c-text-secondary)',
        accent = 'var(--c-chart-categorical-1)',
        muted = 'var(--c-chart-muted)',
        ref = 'var(--c-chart-reference)';
      const frame = (base) => (
        <g>
          {[0, 0.5, 1].map((v) => (
            <g key={v}>
              <line
                x1={left}
                x2={right}
                y1={base - v * H}
                y2={base - v * H}
                stroke={v === 0 ? 'var(--c-chart-axis)' : 'var(--c-chart-grid)'}
              />
              <text x={left - 8} y={base - v * H + 4} textAnchor='end' fontSize='11.5' fill={quiet}>
                {pct(v)}
              </text>
            </g>
          ))}
        </g>
      );
      return (
        <svg
          viewBox='0 0 520 418'
          role='img'
          aria-label='Each round keeps swinging, but the average settles on the exact answer'
          fontSize='12'
        >
          <text x='20' y='26' fontSize='15' fontWeight='600' fill={ink}>
            Each round keeps swinging,
          </text>
          <text x='20' y='46' fontSize='15' fontWeight='600' fill={ink}>
            but the average settles on the exact answer
          </text>
          <line x1='20' x2='42' y1='66' y2='66' stroke={muted} strokeWidth='1.5' />
          <text x='48' y='70' fontSize='12' fill={quiet}>
            that round
          </text>
          <line x1='130' x2='152' y1='66' y2='66' stroke={accent} strokeWidth='2.5' />
          <text x='158' y='70' fontSize='12' fill={quiet}>
            average so far
          </text>
          <line x1='264' x2='286' y1='66' y2='66' stroke={ref} strokeWidth='1.25' strokeDasharray='4 3' />
          <text x='292' y='70' fontSize='12' fill={quiet}>
            exact answer
          </text>
          <g>
            <text x={left} y={baseA - H - 10} fontSize='13' fontWeight='600' fill={ink}>
              How often it bluffs without a Duke
            </text>
            {frame(baseA)}
            <path d={path('bluff', baseA)} fill='none' stroke={muted} strokeWidth='1' {...datum(g)} />
            <line
              x1={left}
              x2={right}
              y1={baseA - exactB * H}
              y2={baseA - exactB * H}
              stroke={ref}
              strokeWidth='1.25'
              strokeDasharray='4 3'
            />
            <path d={path('avgB', baseA)} fill='none' stroke={accent} strokeWidth='2.5' {...datum(g)} />
            <text x={right + 8} y={baseA - exactB * H + 4} fontSize='13' fontWeight='600' fill={ink}>
              {pct(exactB)}
            </text>
          </g>
          <g>
            <text x={left} y={baseB - H - 10} fontSize='13' fontWeight='600' fill={ink}>
              How often a claim is challenged
            </text>
            {frame(baseB)}
            <path d={path('doubt', baseB)} fill='none' stroke={muted} strokeWidth='1' {...datum(g)} />
            <line
              x1={left}
              x2={right}
              y1={baseB - exactC * H}
              y2={baseB - exactC * H}
              stroke={ref}
              strokeWidth='1.25'
              strokeDasharray='4 3'
            />
            <path d={path('avgC', baseB)} fill='none' stroke={accent} strokeWidth='2.5' {...datum(g)} />
            <text x={right + 8} y={baseB - exactC * H + 4} fontSize='13' fontWeight='600' fill={ink}>
              {pct(exactC)}
            </text>
          </g>
          <g>
            {[1, 250, 500, 750, 1000].map((t) => (
              <text key={t} x={x(t)} y={baseB + 18} textAnchor='middle' fontSize='11.5' fill={quiet}>
                {t.toLocaleString('en-GB')}
              </text>
            ))}
            <text x={(left + right) / 2} y={baseB + 36} textAnchor='middle' fontSize='12' fill={quiet}>
              Round
            </text>
          </g>
        </svg>
      );
    }}
  </Chart>
);

export default RegretToy;
