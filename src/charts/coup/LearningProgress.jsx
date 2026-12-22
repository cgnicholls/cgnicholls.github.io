import { Chart } from '../Chart.jsx';

const LearningProgress = () => (
  <Chart
    sources={{
      errors: [
        { m: 0.0, one: 29.0, three: 43.1, four: 19.1 },
        { m: 0.39, one: 19.9, three: 43.1, four: 19.1 },
        { m: 0.48, one: 13.6, three: 43.1, four: 19.1 },
        { m: 0.56, one: 10.7, three: 43.1, four: 19.1 },
        { m: 0.65, one: 8.6, three: 43.1, four: 19.1 },
        { m: 0.73, one: 7.3, three: 43.1, four: 19.1 },
        { m: 0.81, one: 6.4, three: 43.1, four: 19.1 },
        { m: 0.89, one: 5.7, three: 43.1, four: 19.1 },
        { m: 0.96, one: 5.4, three: 43.1, four: 19.1 },
        { m: 1.08, one: 5.1, three: 43.1, four: 19.1 },
        { m: 1.17, one: 5.1, three: 43.1, four: 19.1 },
        { m: 1.26, one: 5.0, three: 43.1, four: 19.1 },
        { m: 1.37, one: 4.9, three: 43.1, four: 19.1 },
        { m: 1.53, one: 4.7, three: 43.1, four: 19.1 },
        { m: 1.68, one: 4.6, three: 43.1, four: 19.1 },
        { m: 1.79, one: 4.6, three: 43.1, four: 19.1 },
        { m: 1.83, one: 4.6, three: 4.7, four: 19.1 },
        { m: 1.86, one: 4.6, three: 4.2, four: 19.1 },
        { m: 1.93, one: 4.6, three: 4.0, four: 19.1 },
        { m: 2.0, one: 4.6, three: 3.9, four: 19.1 },
        { m: 2.07, one: 4.6, three: 3.8, four: 19.1 },
        { m: 2.16, one: 4.6, three: 3.3, four: 19.1 },
        { m: 2.32, one: 4.6, three: 3.0, four: 19.1 },
        { m: 2.49, one: 4.6, three: 2.9, four: 19.1 },
        { m: 2.6, one: 4.6, three: 2.9, four: 12.1 },
        { m: 2.66, one: 4.6, three: 2.9, four: 9.3 },
        { m: 2.69, one: 4.6, three: 2.9, four: 8.9 },
        { m: 2.74, one: 4.6, three: 2.9, four: 8.5 },
        { m: 2.78, one: 4.6, three: 2.9, four: 8.3 },
        { m: 2.84, one: 4.6, three: 2.9, four: 8.2 },
        { m: 3.16, one: 4.4, three: 2.7, four: 8.2 },
        { m: 3.33, one: 4.3, three: 2.6, four: 8.2 },
        { m: 3.46, one: 4.2, three: 2.5, four: 8.2 },
        { m: 3.6, one: 4.1, three: 2.4, four: 8.1 },
        { m: 3.8, one: 4.1, three: 2.2, four: 7.9 },
        { m: 4.02, one: 4.0, three: 2.1, four: 6.6 },
        { m: 4.21, one: 4.0, three: 2.0, four: 5.8 },
        { m: 4.39, one: 3.9, three: 1.9, four: 5.4 },
        { m: 4.6, one: 3.9, three: 1.8, four: 5.2 },
        { m: 4.82, one: 3.8, three: 1.8, four: 5.0 },
        { m: 4.97, one: 3.9, three: 1.7, four: 4.7 },
        { m: 5.13, one: 3.8, three: 1.7, four: 4.5 },
        { m: 5.34, one: 3.8, three: 1.6, four: 4.2 },
        { m: 5.61, one: 3.9, three: 1.6, four: 4.1 },
        { m: 5.87, one: 3.8, three: 1.6, four: 3.8 },
        { m: 6.13, one: 3.8, three: 1.5, four: 3.6 },
        { m: 6.42, one: 3.7, three: 1.5, four: 3.5 },
        { m: 7.14, one: 3.4, three: 1.2, four: 2.8 },
        { m: 7.7, one: 3.0, three: 1.1, four: 2.5 },
        { m: 8.76, one: 1.7, three: 0.7, four: 1.6 },
      ],
      gains: [
        { m: 2.84, gain: 4.42 },
        { m: 3.16, gain: 3.83 },
        { m: 3.26, gain: 4.05 },
        { m: 3.33, gain: 4.57 },
        { m: 3.41, gain: 4.08 },
        { m: 3.46, gain: 4.19 },
        { m: 3.6, gain: 3.63 },
        { m: 3.8, gain: 3.61 },
        { m: 4.02, gain: 3.34 },
        { m: 4.21, gain: 3.01 },
        { m: 4.39, gain: 2.75 },
        { m: 4.6, gain: 3.29 },
        { m: 4.82, gain: 3.34 },
        { m: 4.89, gain: 3.36 },
        { m: 4.97, gain: 3.06 },
        { m: 5.13, gain: 2.79 },
        { m: 5.28, gain: 2.48 },
        { m: 5.34, gain: 2.65 },
        { m: 5.61, gain: 2.71 },
        { m: 5.74, gain: 2.62 },
        { m: 5.87, gain: 2.47 },
        { m: 6.02, gain: 2.31 },
        { m: 6.13, gain: 2.26 },
        { m: 6.26, gain: 2.11 },
        { m: 6.42, gain: 2.11 },
        { m: 7.14, gain: 2.11 },
        { m: 7.7, gain: 1.93 },
        { m: 8.76, gain: 2.19 },
      ],
      marks: [
        { key: 'first', gain: 4.53 },
        { key: 'final', m: 8.76, gain: 1.76 },
      ],
    }}
  >
    {({ errors, gains, marks, datum }) => {
      const ink = 'var(--c-text-primary)',
        quiet = 'var(--c-text-secondary)',
        accent = 'var(--c-chart-categorical-1)',
        grid = 'var(--c-chart-grid)',
        axis = 'var(--c-chart-axis)',
        ref = 'var(--c-chart-reference)';
      const left = 52,
        right = 493,
        x = (m) => left + m * 49,
        yA = (v) => 130 + Math.log(50 / v) * 44,
        yB = (v) => 512 - v * 25;
      const val = (r, k) => (k === 'one' ? r.one : k === 'three' ? r.three : r.four);
      const line = (k) =>
        errors.map((r, i) => `${i ? 'L' : 'M'}${x(r.m).toFixed(1)} ${yA(val(r, k)).toFixed(1)}`).join('');
      const gainLine = gains
        .map((r, i) => `${i ? 'L' : 'M'}${x(r.m).toFixed(1)} ${yB(r.gain).toFixed(1)}`)
        .join('');
      const first = marks.find((r) => r.key === 'first'),
        final = marks.find((r) => r.key === 'final');
      return (
        <svg
          viewBox='0 0 520 562'
          role='img'
          aria-label='Each part of the game is learned in turn, and the exploiter gains less'
          fontSize='12'
        >
          <text x='20' y='26' fontSize='15' fontWeight='600' fill={ink}>
            Each part of the game is learned in turn,
          </text>
          <text x='20' y='46' fontSize='15' fontWeight='600' fill={ink}>
            and the exploiter gains less
          </text>
          <g>
            <text x='20' y='76' fontSize='13' fontWeight='600' fill={ink}>
              How far off the network is
            </text>
            <text x='20' y='93' fontSize='12' fill={quiet}>
              points of win chance; each gridline is half the one above
            </text>
            {[40, 20, 10, 5, 2.5, 1.25].map((v) => (
              <g key={v}>
                <line x1={left} x2={right} y1={yA(v)} y2={yA(v)} stroke={grid} />
                <text x={left - 8} y={yA(v) + 4} textAnchor='end' fontSize='11.5' fill={quiet}>
                  {v}
                </text>
              </g>
            ))}
            <path d={line('three')} fill='none' stroke={accent} strokeOpacity='0.6' strokeWidth='2' />
            <path d={line('four')} fill='none' stroke={accent} strokeOpacity='0.35' strokeWidth='2.5' />
            <path d={line('one')} fill='none' stroke={accent} strokeWidth='2.5' />
            <text x={x(0.35)} y={yA(43.1) - 7} fontSize='12.5' fill={ink}>
              three cards left between them
            </text>
            <text x={x(1.98)} y={yA(19.1) - 7} fontSize='12.5' fill={ink}>
              two cards each
            </text>
            <text x={left + 2} y={yA(4.6) + 19} fontSize='12.5' fill={ink}>
              one card each
            </text>
          </g>
          <g>
            <text x='20' y='352' fontSize='13' fontWeight='600' fill={ink}>
              What the exploiter gains
            </text>
            <text x='20' y='369' fontSize='12' fill={quiet}>
              points of win rate, on the quick test
            </text>
            {[0, 2, 4].map((v) => (
              <g key={v}>
                <line x1={left} x2={right} y1={yB(v)} y2={yB(v)} stroke={v === 0 ? axis : grid} />
                <text x={left - 8} y={yB(v) + 4} textAnchor='end' fontSize='11.5' fill={quiet}>
                  {v}
                </text>
              </g>
            ))}
            <line
              x1={left}
              x2={right}
              y1={yB(first.gain)}
              y2={yB(first.gain)}
              stroke={ref}
              strokeDasharray='4 3'
              {...datum(first, 'gain')}
            />
            <text
              x={left + 6}
              y={yB(first.gain) - 6}
              fontSize='12'
              fill={quiet}
              {...datum(first, 'gain')}
            >{`first version, ${first.gain.toFixed(1)}`}</text>
            <path d={gainLine} fill='none' stroke={accent} strokeWidth='2' />
            {gains.map((r) => (
              <circle key={r.m} cx={x(r.m)} cy={yB(r.gain)} r='3' fill={accent} {...datum(r, 'gain')}>
                <title>{`${r.m.toFixed(1)} million positions: ${r.gain.toFixed(1)} points`}</title>
              </circle>
            ))}
            <circle
              cx={x(final.m)}
              cy={yB(final.gain)}
              r='5'
              fill='var(--c-surface-1)'
              stroke={accent}
              strokeWidth='2'
              {...datum(final, 'gain')}
            />
            <text
              x={x(final.m) - 11}
              y={yB(final.gain) + 17}
              textAnchor='end'
              fontSize='12.5'
              fontWeight='600'
              fill={ink}
              {...datum(final, 'gain')}
            >{`three networks averaged, ${final.gain.toFixed(1)}`}</text>
          </g>
          <g>
            {[0, 2, 4, 6, 8].map((m) => (
              <text key={m} x={x(m)} y='531' textAnchor='middle' fontSize='11.5' fill={quiet}>
                {m}
              </text>
            ))}
            <text x={(left + right) / 2} y='550' textAnchor='middle' fontSize='12' fill={quiet}>
              Positions solved so far, in millions
            </text>
          </g>
        </svg>
      );
    }}
  </Chart>
);

export default LearningProgress;
