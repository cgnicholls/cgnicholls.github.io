import { Chart } from '../Chart.jsx';

const WholeGame = () => (
  <Chart
    sources={{
      rows: [
        {
          turn: 0,
          who: 'start',
          move: 'The deal',
          reply: 'Captain + Contessa for the bot',
          coins: '1–2',
          duke: 37.1,
          contessa: 37.1,
        },
        {
          turn: 1,
          who: 'bot',
          move: 'Bot claims the Duke: a lie',
          reply: 'you let it pass',
          coins: '4–2',
          duke: 61.5,
          contessa: 35.9,
        },
        {
          turn: 2,
          who: 'you',
          move: 'You claim the Duke: true',
          reply: 'the bot lets it pass',
          coins: '4–5',
          duke: 57.6,
          contessa: 41.7,
        },
        {
          turn: 3,
          who: 'bot',
          move: 'Bot claims the Duke: a lie',
          reply: 'you let it pass',
          coins: '7–5',
          duke: 61.5,
          contessa: 43.2,
        },
        {
          turn: 4,
          who: 'you',
          move: 'You claim the Duke: true',
          reply: 'the bot lets it pass',
          coins: '7–8',
          duke: 57.6,
          contessa: 47.6,
        },
        {
          turn: 5,
          who: 'bot',
          move: 'Bot claims the Duke: a lie',
          reply: 'you let it pass',
          coins: '10–8',
          duke: 65.0,
          contessa: 50.2,
        },
        {
          turn: 6,
          who: 'you',
          move: 'You claim the Duke: true',
          reply: 'the bot lets it pass',
          coins: '10–11',
          duke: 64.8,
          contessa: 50.0,
        },
        {
          turn: 7,
          who: 'bot',
          move: 'Bot has to Coup',
          reply: 'you give up your Duke',
          coins: '3–11',
          duke: 55.1,
          contessa: 54.6,
        },
        {
          turn: 8,
          who: 'you',
          move: 'You have to Coup',
          reply: 'the bot gives up its Captain',
          coins: '3–4',
          duke: 8.7,
          contessa: 48.2,
        },
        {
          turn: 9,
          who: 'bot',
          move: 'Bot takes Foreign Aid',
          reply: 'you let it pass',
          coins: '5–4',
          duke: 10.1,
          contessa: 56.2,
        },
      ],
      last: [
        {
          turn: 10,
          move: 'You claim the Assassin: true',
          reply: 'the bot blocks with its real Contessa. You challenge, and lose.',
        },
      ],
    }}
  >
    {({ rows, last, datum }) => {
      const ink = 'var(--c-text-primary)',
        quiet = 'var(--c-text-secondary)',
        accent = 'var(--c-chart-categorical-1)',
        muted = 'var(--c-chart-muted)',
        grid = 'var(--c-chart-grid)';
      const rh = 42,
        topValue = 128,
        sx = (v) => 384 + v * 1.12,
        sy = (i) => topValue + i * rh + 21;
      const end = last.at(0),
        foot = topValue + rows.length * rh;
      const line = (k) =>
        rows
          .map((r, i) => `${i ? 'L' : 'M'}${sx(k === 'duke' ? r.duke : r.contessa).toFixed(1)} ${sy(i)}`)
          .join('');
      return (
        <svg
          viewBox={`0 0 520 ${foot + rh + 10}`}
          role='img'
          aria-label='The whole game: three lies about a Duke, and a real Contessa at the end'
          fontSize='12.5'
        >
          <text x='20' y='26' fontSize='15' fontWeight='600' fill={ink}>
            The whole game: three lies about a Duke,
          </text>
          <text x='20' y='46' fontSize='15' fontWeight='600' fill={ink}>
            and a real Contessa at the end
          </text>
          <text x='332' y='78' textAnchor='middle' fontWeight='600' fill={ink}>
            Coins
          </text>
          <text x='332' y='95' textAnchor='middle' fontSize='12' fill={quiet}>
            bot–you
          </text>
          <text x='440' y='78' textAnchor='middle' fontWeight='600' fill={ink}>
            In the bot's list
          </text>
          <circle cx='393' cy='91' r='4' fill={muted} />
          <text x='401' y='95' fontSize='12' fill={quiet}>
            Duke
          </text>
          <circle cx='440' cy='91' r='4' fill={accent} />
          <text x='448' y='95' fontSize='12' fill={quiet}>
            Contessa
          </text>
          <g>
            {[0, 50, 100].map((v) => (
              <g key={v}>
                <line x1={sx(v)} x2={sx(v)} y1={topValue} y2={foot} stroke={grid} />
                <text
                  x={sx(v)}
                  y={topValue - 7}
                  textAnchor='middle'
                  fontSize='11'
                  fill={quiet}
                >{`${v}%`}</text>
              </g>
            ))}
          </g>
          {rows.map((r, i) => (
            <line key={r.turn} x1='20' x2='500' y1={topValue + i * rh} y2={topValue + i * rh} stroke={grid} />
          ))}
          <line x1='20' x2='500' y1={foot} y2={foot} stroke={grid} />
          <path d={line('duke')} fill='none' stroke={muted} strokeWidth='2' />
          <path d={line('contessa')} fill='none' stroke={accent} strokeWidth='2' />
          {rows.map((r, i) => (
            <g key={r.turn}>
              {r.turn > 0 ? (
                <circle
                  cx='32'
                  cy={sy(i)}
                  r='11'
                  fill={r.who === 'bot' ? accent : 'none'}
                  fillOpacity='0.12'
                  stroke={r.who === 'bot' ? accent : 'var(--c-chart-axis)'}
                  strokeWidth={r.who === 'bot' ? 2 : 1.25}
                />
              ) : null}
              {r.turn > 0 ? (
                <text
                  x='32'
                  y={sy(i) + 4.5}
                  textAnchor='middle'
                  fontWeight='600'
                  fill={ink}
                  {...datum(r, 'turn')}
                >
                  {r.turn}
                </text>
              ) : null}
              <text x='54' y={sy(i) - 3} fontWeight='600' fill={ink} {...datum(r, 'move')}>
                {r.move}
              </text>
              <text x='54' y={sy(i) + 13} fontSize='12' fill={quiet} {...datum(r, 'reply')}>
                {r.reply}
              </text>
              <text x='332' y={sy(i) + 5} textAnchor='middle' fontSize='13' fill={ink} {...datum(r, 'coins')}>
                {r.coins}
              </text>
              <circle cx={sx(r.duke)} cy={sy(i)} r='4.5' fill={muted} {...datum(r, 'duke')}>
                <title>{`Chance that the bot has a Duke, as you see it: ${r.duke.toFixed(0)}%`}</title>
              </circle>
              <circle cx={sx(r.contessa)} cy={sy(i)} r='4.5' fill={accent} {...datum(r, 'contessa')}>
                <title>{`Chance that the bot has a Contessa, as you see it: ${r.contessa.toFixed(0)}%`}</title>
              </circle>
            </g>
          ))}
          <circle cx='32' cy={foot + 21} r='11' fill='none' stroke='var(--c-chart-axis)' strokeWidth='1.25' />
          <text
            x='32'
            y={foot + 25.5}
            textAnchor='middle'
            fontWeight='600'
            fill={ink}
            {...datum(end, 'turn')}
          >
            {end.turn}
          </text>
          <text x='54' y={foot + 18} fontWeight='600' fill={ink} {...datum(end, 'move')}>
            {end.move}
          </text>
          <text x='54' y={foot + 34} fontSize='12' fill={quiet} {...datum(end, 'reply')}>
            {end.reply}
          </text>
        </svg>
      );
    }}
  </Chart>
);

export default WholeGame;
