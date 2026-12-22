const FiveSteps = () => {
  const edge = 'var(--c-chart-axis)',
    accent = 'var(--c-chart-categorical-1)',
    ink = 'var(--c-text-primary)',
    quiet = 'var(--c-text-secondary)';
  const box = (y) => (
    <rect x='64' y={y} width='284' height='58' rx='8' fill='none' stroke={edge} strokeWidth='1.25' />
  );
  return (
    <svg
      viewBox='0 0 520 484'
      role='img'
      aria-label="The same five steps on every turn, the bot's own and yours"
      fontSize='13'
    >
      <defs>
        <marker
          id='steps-arrow'
          viewBox='0 0 10 10'
          refX='9'
          refY='5'
          markerWidth='6'
          markerHeight='6'
          orient='auto-start-reverse'
        >
          <path d='M0 0L10 5L0 10z' fill={edge} />
        </marker>
        <marker
          id='steps-ask'
          viewBox='0 0 10 10'
          refX='9'
          refY='5'
          markerWidth='6'
          markerHeight='6'
          orient='auto-start-reverse'
        >
          <path d='M0 0L10 5L0 10z' fill={accent} />
        </marker>
      </defs>
      <text x='20' y='26' fontSize='15' fontWeight='600' fill={ink}>
        The same five steps on every turn,
      </text>
      <text x='20' y='46' fontSize='15' fontWeight='600' fill={ink}>
        its own and yours
      </text>
      <g fill='none' stroke={edge} strokeWidth='1.25'>
        <path d='M206 124V144' markerEnd='url(#steps-arrow)' />
        <path d='M206 204V224' markerEnd='url(#steps-arrow)' />
        <path d='M206 284V304' markerEnd='url(#steps-arrow)' />
        <path d='M206 364V384' markerEnd='url(#steps-arrow)' />
        <path d='M64 415H34V95H62' markerEnd='url(#steps-arrow)' />
      </g>
      <path
        d='M350 255H390'
        fill='none'
        stroke={accent}
        strokeWidth='1.5'
        markerStart='url(#steps-ask)'
        markerEnd='url(#steps-ask)'
      />
      <g>
        {box(66)}
        <text x='206' y='90' textAnchor='middle' fontWeight='600' fill={ink}>
          1. Write down the position
        </text>
        <text x='206' y='109' textAnchor='middle' fontSize='12' fill={quiet}>
          coins, its own list, your promises
        </text>
      </g>
      <g>
        {box(146)}
        <text x='206' y='170' textAnchor='middle' fontWeight='600' fill={ink}>
          2. Lay out the turn
        </text>
        <text x='206' y='189' textAnchor='middle' fontSize='12' fill={quiet}>
          every action, reply and challenge
        </text>
      </g>
      <g>
        {box(226)}
        <text x='206' y='250' textAnchor='middle' fontWeight='600' fill={ink}>
          3. Search
        </text>
        <text x='206' y='269' textAnchor='middle' fontSize='12' fill={quiet}>
          play the turn against itself 200 times
        </text>
      </g>
      <g>
        {box(306)}
        <text x='206' y='330' textAnchor='middle' fontWeight='600' fill={ink}>
          4. Act
        </text>
        <text x='206' y='349' textAnchor='middle' fontSize='12' fill={quiet}>
          draw a move at random from the plan
        </text>
      </g>
      <g>
        {box(386)}
        <text x='206' y='410' textAnchor='middle' fontWeight='600' fill={ink}>
          5. Update
        </text>
        <text x='206' y='429' textAnchor='middle' fontSize='12' fill={quiet}>
          what the move gave away and promised
        </text>
      </g>
      <g>
        <rect
          x='392'
          y='218'
          width='112'
          height='74'
          rx='8'
          fill={accent}
          fillOpacity='0.12'
          stroke={accent}
          strokeWidth='2'
        />
        <text x='448' y='242' textAnchor='middle' fontWeight='600' fill={ink}>
          Network
        </text>
        <text x='448' y='261' textAnchor='middle' fontSize='12' fill={ink}>
          what is each
        </text>
        <text x='448' y='277' textAnchor='middle' fontSize='12' fill={ink}>
          ending worth?
        </text>
      </g>
      <text x='206' y='466' textAnchor='middle' fontSize='12' fill={quiet}>
        then the next turn starts, whoever moves
      </text>
    </svg>
  );
};

export default FiveSteps;
