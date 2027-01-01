// The stories for Story Detective and Read It Again. In a paragraph, | separates sentences.
// Questions: a(sk) [question, answers with the right one first, words from the sentence that proves it];
// t(rue) and f(alse) [statement, words from the proof]; n(ot told) [statement, why the story can't settle it]; w(ord) [question, answers, which sentence it is in].
const S = (id, lv, title, pic, text, q) => ({ id, lv, title, pic, paras: text.map(p => p.split('|')), sens: text.flatMap(p => p.split('|')), q });
export const STORIES = [
S('pearl', 0, 'The Pink Pearl', 'd_pearl', [
  'Mia and Grandad went down to the beach.|The sun was hot, but the sea was cold.|Mia looked for shells in the wet sand.',
  'Under a green rock, she saw a big white shell.|She opened it very slowly.|Inside was a tiny pink pearl!',
  '“Can I keep it?” asked Mia.|Grandad shook his head.|“It belongs to the sea,” he said.|So Mia kissed the pearl and put it back.'], [
  ['a', 'Who went to the beach with Mia?', ['Grandad', 'Mum', 'A friend'], 'Mia and Grandad went'],
  ['a', 'Where was the big white shell?', ['Under a rock', 'In the sea', 'In a bucket'], 'Under a green rock'],
  ['f', 'The sea was warm.', 'the sea was cold'],
  ['t', 'The pearl was small.', 'tiny pink pearl'],
  ['n', 'Mia went swimming.', 'The story says the sea was cold, but it never says if Mia went in.'],
  ['a', 'What did Mia do with the pearl at the end?', ['She put it back', 'She took it home', 'She gave it to Grandad'], 'kissed the pearl']]),
S('snow', 0, 'Unicorn in the Snow', 'd_uni', [
  'One winter morning, Zara looked out of her window.|The garden was white with snow.|By the old gate stood a little unicorn.',
  'It was shivering.|Zara ran outside with her red blanket.|She put it on the unicorn’s back.|Then she gave it a carrot.',
  'The unicorn stamped its foot three times.|All the snow began to sparkle like stars.|When Zara looked back, the unicorn was gone.|But the blanket was hanging on the gate.'], [
  ['a', 'What time of year is it?', ['Winter', 'Summer', 'Spring'], 'One winter morning'],
  ['a', 'Why did Zara fetch a blanket?', ['The unicorn was cold', 'She wanted to sit down', 'The unicorn was sleepy'], 'It was shivering'],
  ['f', 'The blanket was blue.', 'red blanket'],
  ['a', 'What did the unicorn eat?', ['A carrot', 'An apple', 'Some hay'], 'gave it a carrot'],
  ['n', 'Zara has a brother.', 'The story never says who else is in Zara’s family.'],
  ['t', 'The blanket was left behind.', 'hanging on the gate']]),
S('crab', 0, 'Pip the Crab', 'shell', [
  'Pip was a small red crab.|He lived in a rock pool with his friend Dot.|Dot was a starfish.',
  'One day, a big wave came.|It washed Pip right out of the pool!|He landed on the dry sand.|Pip did not know the way home.',
  'Then he saw five wet marks in the sand.|They were star shapes.|“Dot came to find me!” he said.|Pip followed the stars all the way back to the pool.'], [
  ['a', 'What is Dot?', ['A starfish', 'A crab', 'A fish'], 'Dot was a starfish'],
  ['a', 'How did Pip get out of the pool?', ['A wave washed him out', 'He climbed out', 'A child picked him up'], 'washed Pip right out'],
  ['f', 'Pip was a blue crab.', 'small red crab'],
  ['t', 'Pip was lost.', 'did not know the way home'],
  ['a', 'Who made the star shapes in the sand?', ['Dot', 'Pip', 'A seagull'], 'Dot came to find me'],
  ['n', 'Dot is older than Pip.', 'The story never tells us how old they are.']]),
S('seals', 0, 'All About Seals', 'whale', [
  'Seals live in the sea, but they also rest on land.|They have thick fat under their skin.|It is called blubber, and it keeps them warm.',
  'Seals are very good swimmers.|They use their back flippers to push them along.|On land they are slow, and they wriggle on their tummies.',
  'A baby seal is called a pup.|Many grey seal pups are born with white fur.|Seals eat fish, squid and crabs.|Some seals can hold their breath for half an hour!'], [
  ['a', 'What keeps a seal warm?', ['Blubber', 'Flippers', 'Sand'], 'called blubber'],
  ['f', 'Seals are fast on land.', 'On land they are slow'],
  ['a', 'What is a baby seal called?', ['A pup', 'A calf', 'A cub'], 'called a pup'],
  ['t', 'Seals eat crabs.', 'squid and crabs'],
  ['n', 'Seals like to eat fish best of all.', 'It says seals eat fish, but not which food they like best.'],
  ['a', 'Which part of its body helps a seal to swim?', ['Its back flippers', 'Its tail feathers', 'Its tummy'], 'back flippers to push']]),

S('cake', 1, 'The Disappearing Cakes', 'd_cupcakes', [
  'Every Saturday, Mrs Plum baked twelve cupcakes for the harbour café.|She put them on the windowsill to cool.|This Saturday, when she came back, there were only nine.',
  '“Who has taken my cakes?” cried Mrs Plum.|Her nephew Leo came running.|He looked at the windowsill and rubbed his chin.|There were crumbs, a smear of pink icing, and one long white feather.',
  'Leo tiptoed outside.|On the roof sat a very round seagull.|Its beak was bright pink!|“I think we have found our thief,” Leo giggled.',
  'From then on, Mrs Plum cooled her cakes in the cupboard.|But every Saturday she left one plain bun on the windowsill, just in case.'], [
  ['a', 'How many cakes were taken?', ['Three', 'Nine', 'Twelve'], 'only nine'],
  ['a', 'How did Leo know that the seagull was the thief?', ['Its beak was pink', 'It was sitting down', 'It was round'], 'beak was bright pink'],
  ['a', 'Which clue told Leo to look for a bird?', ['A feather', 'Some crumbs', 'Pink icing'], 'long white feather'],
  ['f', 'Leo was cross with the seagull.', 'Leo giggled'],
  ['n', 'Leo lives with Mrs Plum.', 'We know that he is her nephew, but not where he lives.'],
  ['t', 'Mrs Plum was kind to the seagull in the end.', 'left one plain bun'],
  ['w', 'Leo “tiptoed” outside. Why did he tiptoe?', ['To be quiet', 'To be fast', 'To look tall'], 'Leo tiptoed outside']]),
S('storm', 1, 'The Night of the Storm', 'lantern', [
  'The wind howled around the lighthouse.|Rain hammered on the glass.|Ruby lay in bed and pulled the covers up to her nose.',
  'Suddenly, everything went dark.|The great lamp had gone out!|Far below, Ruby could hear a boat’s horn.|It sounded frightened.',
  'Ruby’s mum was already on the stairs with a tool box.|“I need somebody to hold the torch,” she said.|Ruby’s legs were wobbling, but she climbed all ninety steps.',
  'She held the torch with both hands while Mum worked.|At last there was a click, and the light swept out across the waves.|The little boat turned and sailed safely into the harbour.|“You were my hands tonight,” said Mum.'], [
  ['a', 'How did Ruby feel at the start of the story?', ['Scared', 'Excited', 'Cross'], 'covers up to her nose'],
  ['a', 'What was the problem?', ['The lamp went out', 'The boat sank', 'The stairs were broken'], 'lamp had gone out'],
  ['a', 'What was Ruby’s job?', ['Holding the torch', 'Mending the lamp', 'Sounding the horn'], 'held the torch with both hands'],
  ['t', 'Ruby was brave even though she was frightened.', 'legs were wobbling'],
  ['n', 'Ruby’s dad was on the little boat.', 'The story never says who was on the boat.'],
  ['f', 'There were nineteen steps.', 'ninety steps'],
  ['w', 'Rain “hammered” on the glass. What does this tell you about the rain?', ['It was loud and hard', 'It was soft and light', 'It was made of ice'], 'Rain hammered']]),
S('horn', 1, 'The Unicorn Who Lost Her Sparkle', 'd_unir', [
  'Bluebell was the smallest unicorn on Rainbow Hill.|Her horn used to glitter, but one grey Monday it stopped.|“I must polish it,” she said.|She rubbed it with leaves, with moss, and even with a cloud.|Nothing worked.',
  'On the way home she met a duckling who could not reach the pond.|A high wall was in his way.|Bluebell knelt down, and he hopped across on her back.',
  'Next she met a mole with a thorn in his paw.|Bluebell pulled it out gently with her teeth.|“Thank you!” said the mole.|“But why is your horn so bright?”',
  'Bluebell looked into the pond.|Her horn was shining more than ever before.|She never bothered with polish again.'], [
  ['a', 'What did Bluebell try first?', ['Rubbing her horn', 'Asking the mole', 'Swimming in the pond'], 'rubbed it with leaves'],
  ['a', 'Why couldn’t the duckling reach the pond?', ['There was a wall', 'He was too tired', 'It was too deep'], 'high wall was in his way'],
  ['a', 'What really made her horn shine?', ['Being kind', 'The moss', 'The pond water'], 'Thank you!'],
  ['f', 'Bluebell was the biggest unicorn.', 'the smallest unicorn'],
  ['n', 'The duckling is called Fluff.', 'The story never tells us the duckling’s name.'],
  ['t', 'Bluebell was careful when she helped the mole.', 'pulled it out gently'],
  ['w', 'She never “bothered with” polish again. What does this mean?', ['She did not use it', 'She could not find it', 'She used it every day'], 'never bothered']]),
S('post', 1, 'How a Letter Travels', 'postbox', [
  'Imagine you write a letter to a friend who lives far away.|How does it get there?|First, you put it in an envelope, write the address and stick on a stamp.|The stamp shows that you have paid.',
  'Next, you drop it into a postbox.|A postal worker empties the box and takes the letters to a sorting office.|There, a machine reads the postcode and sends each letter to the right pile.|It can sort thousands of letters every hour.',
  'The letters then travel at night by lorry, train or plane.|Early in the morning, a postal worker packs them into a bag in the order of the streets.|Finally, your letter drops through your friend’s door.'], [
  ['a', 'What does a stamp show?', ['That you have paid', 'Who wrote the letter', 'Where the letter is going'], 'stamp shows that'],
  ['a', 'What does the machine read?', ['The postcode', 'The stamp', 'The whole letter'], 'reads the postcode'],
  ['f', 'Letters travel in the middle of the day.', 'travel at night'],
  ['t', 'Some letters go by plane.', 'lorry, train or plane'],
  ['n', 'Most letters are birthday cards.', 'It never says what is inside most letters.'],
  ['a', 'What happens just after the postbox is emptied?', ['Letters go to a sorting office', 'Letters go through the door', 'Somebody sticks on a stamp'], 'sorting office'],
  ['w', 'Which word tells you that this is the last thing to happen?', ['Finally', 'Next', 'Early'], 'Finally, your letter']]),

S('kite', 2, 'The Kite Maker', 'kite', [
  'In a narrow house at the end of Mermaid Lane lived Mr Okoro, who made kites.|Nobody in the village had ever seen him fly one.|“He must be afraid of heights,” whispered the children.|“He must be terribly grumpy,” said others, for his curtains were always closed.',
  'One breezy afternoon, Tilly’s ball bounced over his wall.|She knocked, though her heart was thumping.|The door creaked open, and she gasped.|Dragons, fish and golden birds hung from every beam, trembling as though they were alive.',
  '“They’re wonderful!” said Tilly.|“Why don’t you fly them?”|Mr Okoro tapped his walking stick on the floor.|“You need quick legs to launch a kite,” he sighed. “Mine are slow now.”',
  'Tilly looked down at her muddy trainers and grinned.|On Sunday the whole village stood on the cliff with their mouths open.|Tilly ran, a silver dragon soared, and Mr Okoro held the string, laughing like a boy.'], [
  ['a', 'Why did people think that Mr Okoro was grumpy?', ['His curtains were always closed', 'He shouted at Tilly', 'He kept the ball'], 'curtains were always closed'],
  ['a', 'How did Tilly feel when she knocked on the door?', ['Nervous', 'Bored', 'Angry'], 'heart was thumping'],
  ['a', 'What was the real reason he did not fly his kites?', ['He could not run', 'He was afraid of heights', 'He did not like them'], 'Mine are slow now'],
  ['a', 'Why did Tilly look at her trainers and grin?', ['She could do the running for him', 'She wanted new shoes', 'She was sorry about the mud'], 'looked down at her muddy trainers'],
  ['f', 'The kites were hanging outside.', 'hung from every beam'],
  ['n', 'Mr Okoro used to be a sailor.', 'The story never says what he did before.'],
  ['w', 'The silver dragon “soared”. Which word means nearly the same?', ['flew high', 'crashed', 'whispered'], 'silver dragon soared'],
  ['t', 'The villagers were amazed.', 'mouths open']]),
S('key', 2, 'The Key in the Clock', 'key', [
  'The grandfather clock in Aunt Beatrix’s hall had not ticked for thirty years.|“It’s broken,” said everybody.|But Nadia noticed something odd.|Its hands pointed to twenty-five past four, and scratched on the glass was a tiny crescent moon.',
  'That night, moonlight slid through the window and across the floor.|Nadia crept downstairs in her socks.|At exactly twenty-five past four, the moonbeam touched the third floorboard from the clock.|She pressed it, and it lifted like a lid.',
  'Beneath it lay a brass key wrapped in a faded ribbon.|With shaking fingers she tried it in the clock.|It turned.|Out slid a secret drawer, and inside was a letter that began, “To whoever is curious enough…”',
  'By breakfast, the clock was ticking again.|Aunt Beatrix dropped her toast.|“How on earth did you mend it?” she cried.|“I didn’t,” said Nadia. “I just listened to what it was telling me.”'], [
  ['a', 'Which two clues did Nadia notice on the clock?', ['The time and a moon', 'A key and a ribbon', 'A letter and a drawer'], 'tiny crescent moon'],
  ['a', 'Why did Nadia wear only socks?', ['So that nobody would hear her', 'Because she had lost her shoes', 'Because the floor was wet'], 'crept downstairs in her socks'],
  ['a', 'Where was the key hidden?', ['Under the floor', 'Inside the clock', 'Behind the window'], 'lifted like a lid'],
  ['f', 'The ribbon looked brand new.', 'faded ribbon'],
  ['a', 'How do you know that Aunt Beatrix was surprised?', ['She dropped her toast', 'She smiled', 'She went to bed'], 'dropped her toast'],
  ['n', 'Aunt Beatrix wrote the letter.', 'We are never told who wrote it.'],
  ['w', 'Moonlight “slid” across the floor. How did it move?', ['Smoothly and quietly', 'With a bang', 'Very fast'], 'moonlight slid'],
  ['t', 'The clock had been silent for a very long time.', 'thirty years']]),
S('octopus', 2, 'The Cleverest Animal in the Sea', 'fish', [
  'An octopus has eight arms, three hearts and blue blood.|It has no bones at all, so even a large octopus can squeeze through a gap the size of a coin.|This is very useful when a hungry shark is nearby.',
  'An octopus has other tricks too.|It can change the colour of its skin in less than a second to match the rocks around it.|If that fails, it squirts a cloud of dark ink and escapes while its enemy is confused.',
  'Scientists have watched octopuses unscrew the lids of jars to reach the food inside.|One octopus, called Inky, lived in an aquarium in New Zealand.|In 2016 he squeezed out of his tank at night, slid across the floor and vanished down a pipe that led to the sea.|Nobody has seen him since.'], [
  ['a', 'Why can an octopus fit through tiny gaps?', ['It has no bones', 'It has eight arms', 'It has blue blood'], 'no bones at all'],
  ['a', 'What does an octopus do if changing colour does not work?', ['Squirts ink', 'Bites the shark', 'Hides in a jar'], 'cloud of dark ink'],
  ['f', 'An octopus has one heart.', 'three hearts'],
  ['t', 'An octopus can open a jar.', 'unscrew the lids'],
  ['a', 'How did Inky get to the sea?', ['Down a pipe', 'In a bucket', 'Through a window'], 'down a pipe'],
  ['n', 'Inky is living happily in the sea.', 'Nobody has seen him since, so we can’t be sure.'],
  ['w', 'Inky “vanished”. What does this mean?', ['He disappeared', 'He got stuck', 'He fell asleep'], 'vanished down a pipe'],
  ['a', 'Why does an octopus change its colour?', ['To hide', 'To keep warm', 'To find a friend'], 'match the rocks']]),
S('stage', 2, 'Star of the Show', 'd_boppers', [
  'Amara had practised her song forty-one times.|She had sung it to the cat, to the bath and to a row of potatoes.|She knew every word.',
  'But now the hall was full, and three hundred faces were looking at her.|The piano began.|Amara opened her mouth and nothing came out.|Her cheeks burned.',
  'In the front row, somebody small stood up on a chair.|It was her little cousin Kofi, wearing his bobbing star headband.|He wiggled his head so that the stars danced madly, and he crossed his eyes.',
  'Amara burst out laughing.|The laugh loosened something in her throat.|She nodded to the pianist, who smiled and began again.|This time, her voice filled every corner of the hall.|When the clapping stopped at last, Amara pointed to the front row.|“He’s the star,” she said.'], [
  ['a', 'Why couldn’t Amara sing at first?', ['She was too nervous', 'She forgot the words', 'She had a cold'], 'three hundred faces'],
  ['f', 'Amara did not know the words.', 'knew every word'],
  ['a', 'How did Kofi help her?', ['He made her laugh', 'He sang with her', 'He played the piano'], 'burst out laughing'],
  ['a', 'What does “Her cheeks burned” tell us?', ['She was embarrassed', 'She was too near a fire', 'She was sunburnt'], 'Her cheeks burned'],
  ['n', 'Amara won a prize.', 'The people clapped, but no prize is mentioned.'],
  ['t', 'The pianist was patient with Amara.', 'smiled and began again'],
  ['a', 'Why did Amara say that Kofi was the star?', ['He had helped her to be brave', 'He sang better than her', 'It was his birthday'], 'He’s the star'],
  ['a', 'How do we know that she sang loudly the second time?', ['Her voice filled the hall', 'She stood on a chair', 'She laughed'], 'filled every corner']]),

S('island', 3, 'The Island That Moved', 'rock', [
  'Captain Isla Finch had sailed past Hump Island a hundred times, and she was certain of one thing: it had moved.|Last week it had been north of the lighthouse.|Today it lay to the east.|Her crew exchanged glances.|“Islands don’t wander, Captain,” said the cook kindly, as though speaking to a toddler.',
  'Isla rowed ashore alone.|The ground was oddly smooth, and warm beneath her boots.|There were no trees, only a scattering of barnacles.|She knelt and pressed her ear to it.|Boom… boom… boom.|It was slow and steady, like a drum in a distant room.',
  'Then she saw the rope.|Thick as her arm and green with age, it was wound tightly around the island and vanished into the depths.|No wonder it could only drift in circles!|Isla drew her knife.|It took her until sunset, and her palms were raw, but at last the rope snapped.',
  'For a moment nothing happened.|Then the whole island sighed.|A fountain burst from its far end, and an enormous dark eye, wrinkled at the corners, opened beside her boat.|It looked at her for a long time.|Afterwards, no map ever showed Hump Island again, but no ship of Isla’s was ever lost in a storm.'], [
  ['a', 'What was Hump Island really?', ['A whale', 'A ship', 'A volcano'], 'fountain burst'],
  ['a', 'What did the crew think when the captain said the island had moved?', ['That she was mistaken', 'That she was lying to scare them', 'That she was right'], 'as though speaking to a toddler'],
  ['a', 'What was the “Boom… boom… boom”?', ['A heartbeat', 'A drum', 'Thunder'], 'slow and steady'],
  ['a', 'Why did the island only move in circles?', ['It was tied up', 'It was asleep', 'The wind blew it'], 'wound tightly around'],
  ['t', 'Cutting the rope was hard work.', 'palms were raw'],
  ['f', 'The rope was new.', 'green with age'],
  ['n', 'Captain Finch tied the rope there herself, long ago.', 'The story never says who left the rope there.'],
  ['a', 'What do you think the whale did afterwards?', ['Kept Isla’s ships safe', 'Followed the cook', 'Went back to sleep in the same place'], 'no ship of Isla’s was ever lost'],
  ['w', 'Her crew “exchanged glances”. What did they do?', ['Looked at each other', 'Swapped presents', 'Shouted'], 'exchanged glances']]),
S('painter', 3, 'The Girl Who Painted the Sea', 'd_rainbow', [
  'Nobody could agree what colour the sea was.|“Blue,” said the fishermen.|“Green,” said the baker, who looked at it only on rainy days.|“Grey,” grumbled the harbour master, who grumbled about most things.',
  'Ines said nothing.|She was new to the town and had been told that nobody wanted the opinion of a seven-year-old.|Instead, each dawn she carried her paints to the end of the jetty, and painted one small square.|Then she went home to breakfast.',
  'By December she had two hundred squares, hidden beneath her bed like a secret.|When the town hall needed something to cover a crack in its longest wall, her mother suggested, rather shyly, that Ines might have an idea.',
  'It took all night to pin them up.|In the morning the townspeople filed in, and the chatter died away.|There was the sea in silver, in rose, in ink-black and lemon and jade.|The fishermen found their blue.|The baker found her green.|The harbour master stood before a single square of soft grey, streaked with gold, and blew his nose loudly.|“Well,” he said at last. “It seems that we were all right.”'], [
  ['a', 'Why did the baker think the sea was green?', ['She only looked at it when it rained', 'She did not like blue', 'She was joking'], 'only on rainy days'],
  ['a', 'Why did Ines keep quiet at first?', ['She had been told nobody wanted to know', 'She did not know the answer', 'She could not speak the language'], 'nobody wanted the opinion'],
  ['a', 'When did Ines do her painting?', ['Very early in the morning', 'After breakfast', 'At night'], 'each dawn'],
  ['a', 'Why did the harbour master blow his nose loudly?', ['The painting had moved him', 'He had a cold', 'He was cross about the wall'], 'blew his nose'],
  ['f', 'Everybody chatted loudly when they saw the paintings.', 'chatter died away'],
  ['t', 'Ines had kept her paintings secret.', 'like a secret'],
  ['n', 'Ines’s mother was a painter too.', 'We only know that her mother suggested the idea.'],
  ['a', 'What did the harbour master mean by “we were all right”?', ['The sea can be every one of those colours', 'Everyone was feeling well', 'Only he was correct'], 'we were all right'],
  ['w', 'The people “filed in”. How did they come in?', ['One after another', 'In a great rush', 'Through the window'], 'townspeople filed in']]),
S('grace', 3, 'Grace Darling', 'boat', [
  'Grace Darling was born in 1815 and grew up in a lighthouse on a tiny island off the coast of Northumberland.|Her father was the lighthouse keeper.|There was no school on the island, so her parents taught her to read and write at home.',
  'Before dawn on the seventh of September 1838, a ship called the Forfarshire struck the rocks in a violent storm.|Peering from her bedroom window, Grace spotted the wreck.|When it grew lighter, she and her father saw survivors clinging to a rock.',
  'The sea was too rough for the lifeboat to be launched from the shore.|Grace and her father set out in their own rowing boat instead.|They had to take the long way round, nearly a mile, to shelter from the wind.|While her father helped people from the rock, Grace held the boat steady by herself.|Together, nine people were saved.',
  'Newspapers all over Britain told the story, and Grace became famous.|People wrote to ask for locks of her hair.|Queen Victoria sent her fifty pounds.|Yet Grace disliked the fuss, and she went on living quietly at the lighthouse.'], [
  ['a', 'Who taught Grace to read?', ['Her parents', 'A school teacher', 'Queen Victoria'], 'her parents taught her'],
  ['a', 'Why did they not wait for the lifeboat?', ['The sea was too rough for it to set out', 'It was broken', 'It was already full'], 'too rough for the lifeboat'],
  ['a', 'Why did they row the long way round?', ['To keep out of the wind', 'They were lost', 'To meet another boat'], 'shelter from the wind'],
  ['t', 'Grace looked after the boat on her own for a while.', 'steady by herself'],
  ['f', 'Grace loved being famous.', 'disliked the fuss'],
  ['n', 'Grace was a better rower than her father.', 'They both rowed, but nobody compares them.'],
  ['a', 'How old was Grace in September 1838?', ['About 22', 'About 15', 'About 38'], 'born in 1815'],
  ['a', 'How do we know that the rescue was dangerous?', ['There was a violent storm', 'It was a long time ago', 'The boat was made of wood'], 'violent storm'],
  ['w', 'The survivors were “clinging” to a rock. What does this mean?', ['Holding on tightly', 'Sleeping', 'Jumping off'], 'clinging to a rock']]),
S('wish', 3, 'The Third Wish', 'd_globe', [
  'The snow globe cost fifty pence at the jumble sale, because it was cracked.|Inside, a unicorn no bigger than a thumbnail stood beneath a bare tree.|When Hattie shook it, the unicorn sneezed.',
  '“Do be careful,” it said, in a voice like a teaspoon on china.|“You have three wishes. Kindly don’t waste them.”|Hattie, who was sensible, thought hard.|First she wished that her brother’s cough would disappear, and through the wall the coughing stopped.|Next she wished for a pair of roller skates, because she was sensible but not a saint.',
  'She saved the third wish.|All through January she carried the globe in her pocket, and in the evenings they talked.|She learned that the unicorn’s name was Ptarmigan, that the P was silent, and that he had not felt real grass for two hundred years.',
  'On the first day of spring, Hattie took the globe to the top of the hill.|“I’ve decided,” she said.|Ptarmigan looked at his tiny tree.|“I shall miss our talks,” he said quietly, for he was no fool.|The glass went as thin as a bubble, and then there was no glass at all.|On windy evenings, Hattie still leaves her window open.|Sometimes, in the morning, there is grass on the carpet.'], [
  ['a', 'Why was the snow globe so cheap?', ['It was cracked', 'It was tiny', 'It had no snow'], 'because it was cracked'],
  ['a', 'What was Hattie’s first wish for?', ['Her brother to get better', 'A pair of roller skates', 'A unicorn'], 'brother’s cough'],
  ['a', 'What was the third wish?', ['To set Ptarmigan free', 'To keep Ptarmigan for ever', 'To make it spring'], 'no glass at all'],
  ['a', 'How did Ptarmigan know what she would wish?', ['He was clever', 'She told him', 'He read her mind by magic'], 'he was no fool'],
  ['f', 'You say the P in “Ptarmigan”.', 'the P was silent'],
  ['a', 'What does the grass on the carpet tell us?', ['Ptarmigan comes back to visit', 'Hattie forgot to wipe her feet', 'Her window is broken'], 'grass on the carpet'],
  ['n', 'Hattie’s brother is older than her.', 'We hear about his cough, but not how old he is.'],
  ['t', 'Ptarmigan had been in the globe for a very long time.', 'two hundred years'],
  ['w', 'She was “sensible but not a saint”. What does this mean?', ['She was mostly good, but wanted a treat too', 'She was never kind', 'She was always perfect'], 'not a saint']])
];
const SAY = { live: 'liv', lives: 'livs', wound: 'wownd' }, YEAR = { 1815: 'eighteen fifteen', 1838: 'eighteen thirty-eight', 2016: 'twenty sixteen' };
export const plain = s => s.replace(/1815|1838|2016/g, y => YEAR[y]).replace(/[“”]/g, '').replace(/…/g, '...'), wordsIn = s => s.split(/\s+/).filter(Boolean).length, clean = w => w.toLowerCase().replace(/’s$/, '').replace(/^[^a-z]+|[^a-z]+$/g, '');
for (const s of STORIES) { s.words = s.sens.reduce((n, x) => n + wordsIn(x), 0); s.vocab = [...new Set(s.sens.flatMap(x => x.split(/[\s—]+/).map(clean)).filter(w => w.length > 2 || w === 'he'))]; }
export const proof = (s, q) => q[0] === 'n' ? -1 : s.sens.findIndex(x => x.includes(q.at(-1)));
/** What the voice says for one story: its sentences, its questions and each of its longer words. */
export const pack = s => ({ [`de.${s.id}.t`]: s.title + '.', ...Object.fromEntries(s.sens.map((x, i) => [`de.${s.id}.s${i}`, plain(x)])), ...Object.fromEntries(s.q.map((q, i) => [`de.${s.id}.q${i}`, plain(('tfn'.includes(q[0]) ? 'True, false, or can’t tell? ' : '') + q[1])])), ...Object.fromEntries(s.vocab.map(w => ['w.' + w, (SAY[w] || w) + '.'])) });
export const PACKS = Object.fromEntries(STORIES.map(s => ['de-' + s.id, pack(s)]));
