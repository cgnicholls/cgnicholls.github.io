const TrainingLoop = () => {
  const edge = 'var(--c-chart-axis)',
    accent = 'var(--c-chart-categorical-1)',
    ink = 'var(--c-text-primary)',
    quiet = 'var(--c-text-secondary)';
  const box = (x, y, main) => (
    <rect
      x={x}
      y={y}
      width='144'
      height='90'
      rx='8'
      fill={main ? accent : 'none'}
      fillOpacity={main ? 0.12 : 1}
      stroke={main ? accent : edge}
      strokeWidth={main ? 2 : 1.25}
    />
  );
  return (
    <svg
      viewBox='0 0 520 376'
      role='img'
      aria-label='Search teaches the network, and the network sharpens the search'
      fontSize='13'
    >
      <defs>
        <marker
          id='loop-arrow'
          viewBox='0 0 10 10'
          refX='9'
          refY='5'
          markerWidth='6'
          markerHeight='6'
          orient='auto-start-reverse'
        >
          <path d='M0 0L10 5L0 10z' fill={edge} />
        </marker>
      </defs>
      <text x='20' y='26' fontSize='15' fontWeight='600' fill={ink}>
        Search teaches the network,
      </text>
      <text x='20' y='46' fontSize='15' fontWeight='600' fill={ink}>
        and the network sharpens the search
      </text>
      <g fill='none' stroke={edge} strokeWidth='1.25'>
        <path d='M168 155H186' markerEnd='url(#loop-arrow)' />
        <path d='M332 155H350' markerEnd='url(#loop-arrow)' />
        <path d='M424 200V262' markerEnd='url(#loop-arrow)' />
        <path d='M352 307H170' markerEnd='url(#loop-arrow)' />
        <path d='M260 307V202' markerEnd='url(#loop-arrow)' />
        <path d='M96 262V202' markerEnd='url(#loop-arrow)' />
        <path d='M260 110V90H96V108' markerEnd='url(#loop-arrow)' />
      </g>
      <text x='178' y='82' textAnchor='middle' fontSize='12' fill={quiet}>
        play the turn, carry on from there
      </text>
      <text x='268' y='240' fontSize='12' fill={quiet}>
        better network
      </text>
      <g>
        {box(24, 110, false)}
        <text x='96' y='132' textAnchor='middle' fontWeight='600' fill={ink}>
          1. Pick a position
        </text>
        <text x='96' y='151' textAnchor='middle' fontSize='12' fill={quiet}>
          from a practice game,
        </text>
        <text x='96' y='167' textAnchor='middle' fontSize='12' fill={quiet}>
          or one where the
        </text>
        <text x='96' y='183' textAnchor='middle' fontSize='12' fill={quiet}>
          exploiter won
        </text>
      </g>
      <g>
        {box(188, 110, false)}
        <text x='260' y='132' textAnchor='middle' fontWeight='600' fill={ink}>
          2. Solve one turn
        </text>
        <text x='260' y='151' textAnchor='middle' fontSize='12' fill={quiet}>
          with CFR, asking the
        </text>
        <text x='260' y='167' textAnchor='middle' fontSize='12' fill={quiet}>
          current network
        </text>
        <text x='260' y='183' textAnchor='middle' fontSize='12' fill={quiet}>
          about each ending
        </text>
      </g>
      <g>
        {box(352, 110, false)}
        <text x='424' y='132' textAnchor='middle' fontWeight='600' fill={ink}>
          3. Keep the results
        </text>
        <text x='424' y='151' textAnchor='middle' fontSize='12' fill={quiet}>
          how often each hand
        </text>
        <text x='424' y='167' textAnchor='middle' fontSize='12' fill={quiet}>
          won, averaged over
        </text>
        <text x='424' y='183' textAnchor='middle' fontSize='12' fill={quiet}>
          the search
        </text>
      </g>
      <g>
        {box(352, 264, true)}
        <text x='424' y='286' textAnchor='middle' fontWeight='600' fill={ink}>
          4. Retrain
        </text>
        <text x='424' y='305' textAnchor='middle' fontSize='12' fill={ink}>
          the network learns to
        </text>
        <text x='424' y='321' textAnchor='middle' fontSize='12' fill={ink}>
          give those answers
        </text>
        <text x='424' y='337' textAnchor='middle' fontSize='12' fill={ink}>
          straight away
        </text>
      </g>
      <g>
        {box(24, 264, false)}
        <text x='96' y='286' textAnchor='middle' fontWeight='600' fill={ink}>
          5. Attack it
        </text>
        <text x='96' y='305' textAnchor='middle' fontSize='12' fill={quiet}>
          the exploiter finds
        </text>
        <text x='96' y='321' textAnchor='middle' fontSize='12' fill={quiet}>
          where the bot gives
        </text>
        <text x='96' y='337' textAnchor='middle' fontSize='12' fill={quiet}>
          the most away
        </text>
      </g>
    </svg>
  );
};

export default TrainingLoop;
