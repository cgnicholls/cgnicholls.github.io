export const site = {
  name: 'Chris Nicholls',
  description: 'Notes on games, maths and machine learning.',
  github: 'https://github.com/cgnicholls',
};

export const longDate = (d: Date) =>
  d.toLocaleDateString('en-GB', { day: 'numeric', month: 'long', year: 'numeric', timeZone: 'UTC' });
