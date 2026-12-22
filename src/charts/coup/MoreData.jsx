import { Chart } from '../Chart.jsx';

const MoreData = () => (
  <Chart
    sources={{
      rows: [
        { positions: 0.29, short: '0.3', error: 1.95, gain: 2.67 },
        { positions: 0.59, short: '0.6', error: 1.65, gain: 2.73 },
        { positions: 1.17, short: '1.2', error: 1.47, gain: 2.59 },
        { positions: 2.34, short: '2.3', error: 1.33, gain: 2.61 },
      ],
    }}
  >
    {({ rows, datum }) => {
      const ink = 'var(--c-text-primary)',
        quiet = 'var(--c-text-secondary)',
        accent = 'var(--c-chart-categorical-1)',
        grid = 'var(--c-chart-grid)';
      const lx = (i) => 64 + i * 54,
        rx = (i) => 322 + i * 54,
        y = (v) => 262 - v * 48;
      const lineL = rows.map((r, i) => `${i ? 'L' : 'M'}${lx(i)} ${y(r.error).toFixed(1)}`).join(''),
        lineR = rows.map((r, i) => `${i ? 'L' : 'M'}${rx(i)} ${y(r.gain).toFixed(1)}`).join('');
      return (
        <svg
          viewBox='0 0 520 318'
          role='img'
          aria-label='Eight times the data makes the network more accurate, but the bot is no harder to beat'
          fontSize='12'
        >
          <text x='20' y='26' fontSize='15' fontWeight='600' fill={ink}>
            Eight times the data gives a more accurate
          </text>
          <text x='20' y='46' fontSize='15' fontWeight='600' fill={ink}>
            network, but a bot that is no harder to beat
          </text>
          <text x='44' y='78' fontSize='13' fontWeight='600' fill={ink}>
            How far off the network is
          </text>
          <text x='44' y='95' fontSize='12' fill={quiet}>
            points of win chance
          </text>
          <text x='302' y='78' fontSize='13' fontWeight='600' fill={ink}>
            What the exploiter gains
          </text>
          <text x='302' y='95' fontSize='12' fill={quiet}>
            points of win rate, quick test
          </text>
          <g>
            {[0].map((v) => (
              <g key={v}>
                <line x1='44' x2='246' y1={y(v)} y2={y(v)} stroke='var(--c-chart-axis)' />
                <line x1='302' x2='504' y1={y(v)} y2={y(v)} stroke='var(--c-chart-axis)' />
                <text x='34' y={y(v) + 4} textAnchor='end' fontSize='11.5' fill={quiet}>
                  {v}
                </text>
                <text x='292' y={y(v) + 4} textAnchor='end' fontSize='11.5' fill={quiet}>
                  {v}
                </text>
              </g>
            ))}
          </g>
          <path d={lineL} fill='none' stroke={accent} strokeWidth='2.5' />
          <path d={lineR} fill='none' stroke={accent} strokeWidth='2.5' />
          {rows.map((r, i) => (
            <g key={r.positions}>
              <circle cx={lx(i)} cy={y(r.error)} r='4' fill={accent} {...datum(r, 'error')}>
                <title>{`${r.positions} million positions: off by ${r.error.toFixed(2)} points on average`}</title>
              </circle>
              <text
                x={lx(i)}
                y={y(r.error) - 10}
                textAnchor='middle'
                fontSize='12.5'
                fontWeight='600'
                fill={ink}
                {...datum(r, 'error')}
              >
                {(Math.round(r.error * 10 + 0.001) / 10).toFixed(1)}
              </text>
              <circle cx={rx(i)} cy={y(r.gain)} r='4' fill={accent} {...datum(r, 'gain')}>
                <title>{`${r.positions} million positions: the exploiter gains ${r.gain.toFixed(2)} points`}</title>
              </circle>
              <text
                x={rx(i)}
                y={y(r.gain) + 20}
                textAnchor='middle'
                fontSize='12.5'
                fontWeight='600'
                fill={ink}
                {...datum(r, 'gain')}
              >
                {(Math.round(r.gain * 10 + 0.001) / 10).toFixed(1)}
              </text>
              <text x={lx(i)} y='280' textAnchor='middle' fontSize='11.5' fill={quiet} {...datum(r, 'short')}>
                {r.short}
              </text>
              <text x={rx(i)} y='280' textAnchor='middle' fontSize='11.5' fill={quiet} {...datum(r, 'short')}>
                {r.short}
              </text>
            </g>
          ))}
          <text x='145' y='300' textAnchor='middle' fontSize='12' fill={quiet}>
            million positions to learn from
          </text>
          <text x='403' y='300' textAnchor='middle' fontSize='12' fill={quiet}>
            million positions to learn from
          </text>
        </svg>
      );
    }}
  </Chart>
);

export default MoreData;
