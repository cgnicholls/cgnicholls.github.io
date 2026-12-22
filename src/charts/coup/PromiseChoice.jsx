const PromiseChoice = () => {
  const edge = 'var(--c-chart-axis)',
    accent = 'var(--c-chart-categorical-1)',
    ink = 'var(--c-text-primary)',
    quiet = 'var(--c-text-secondary)';
  return (
    <svg
      viewBox='0 0 520 436'
      role='img'
      aria-label='Each of your hands takes its promise or plays on'
      fontSize='13'
    >
      <defs>
        <marker
          id='promise-arrow'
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
      <text x='20' y='28' fontSize='15' fontWeight='600' fill={ink}>
        Each of your hands takes its promise or plays on
      </text>
      <g fill='none' stroke={edge} strokeWidth='1.25'>
        <path d='M240 118V142H122V166' markerEnd='url(#promise-arrow)' />
        <path d='M240 142H358V166' markerEnd='url(#promise-arrow)' />
        <path d='M358 244V292' markerEnd='url(#promise-arrow)' />
        <path d='M462 331H496V88H352' markerEnd='url(#promise-arrow)' />
      </g>
      <g>
        <rect x='130' y='58' width='220' height='60' rx='8' fill='none' stroke={edge} strokeWidth='1.25' />
        <text x='240' y='83' textAnchor='middle' fontWeight='600' fill={ink}>
          One of your 15 hands
        </text>
        <text x='240' y='103' textAnchor='middle' fontSize='12' fill={quiet}>
          here Duke + Assassin
        </text>
      </g>
      <g>
        <rect x='20' y='168' width='204' height='76' rx='8' fill='none' stroke={edge} strokeWidth='1.25' />
        <text x='122' y='192' textAnchor='middle' fontWeight='600' fill={ink}>
          Take the promise
        </text>
        <text x='122' y='211' textAnchor='middle' fontSize='12' fill={quiet}>
          win 52.2% of the time
        </text>
        <text x='122' y='227' textAnchor='middle' fontSize='12' fill={quiet}>
          and leave the search
        </text>
      </g>
      <g>
        <rect
          x='256'
          y='168'
          width='204'
          height='76'
          rx='8'
          fill={accent}
          fillOpacity='0.12'
          stroke={accent}
          strokeWidth='2'
        />
        <text x='358' y='192' textAnchor='middle' fontWeight='600' fill={ink}>
          Play on
        </text>
        <text x='358' y='211' textAnchor='middle' fontSize='12' fill={ink}>
          and take your chances
        </text>
        <text x='358' y='227' textAnchor='middle' fontSize='12' fill={ink}>
          against the new plan
        </text>
      </g>
      <g>
        <rect x='256' y='294' width='204' height='76' rx='8' fill='none' stroke={edge} strokeWidth='1.25' />
        <text x='358' y='318' textAnchor='middle' fontWeight='600' fill={ink}>
          The bot's new plan
        </text>
        <text x='358' y='337' textAnchor='middle' fontSize='12' fill={quiet}>
          adjusts to the hands
        </text>
        <text x='358' y='353' textAnchor='middle' fontSize='12' fill={quiet}>
          that chose to play on
        </text>
      </g>
      <text x='424' y='80' textAnchor='middle' fontSize='12' fill={quiet}>
        every round
      </text>
      <text x='20' y='398' fontSize='12' fill={quiet}>
        If the new plan is too kind to a hand, that hand plays on more often.
      </text>
      <text x='20' y='415' fontSize='12' fill={quiet}>
        Its weight in the search grows until the plan has dealt with it.
      </text>
    </svg>
  );
};

export default PromiseChoice;
