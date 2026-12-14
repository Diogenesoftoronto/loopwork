// Synthetic utterances, independent of the local feedback store.
const scenarios = {
  keating: {
    product:'Keating', icon:'graduation-cap', title:'When should the tutor step in?',
    blurb:'Type as a learner or replay an example. Watch the tutor adapt, word by word.',
    source:'Learner message', receiver:'Tutor move', placeholder:'Type what you would say to your tutor…',
    tags:['Working','Stuck','Insight'],
    policy:[
      ['Give space','Let the learner finish their attempt before responding.'],
      ['Offer a hint','“Would a small hint about the next step help?”'],
      ['Check understanding','“What made it click? Try explaining that step in your own words.”'],
      ['Keep listening','Wait for a clearer signal before offering help.']
    ],
    seeds:[
      ['I’m trying','I’ll try','I’ll try subtracting','I am working through it','Let me try it myself','Let me think','I want to work it out','Give me a minute','I want to try on my own','I’ll start by dividing','I’m trying the next step','my first step is','I can solve this myself','I’m still working on it','I am thinking','Don’t tell me','hold on a second','I need more time','Can I try again','I want to figure it out alone','working on the problem','I’ll multiply','I’ll divide by three','I’ll start with','first I would','I’ll write it out','I’ll subtract six'],
      ['I do not understand','I do not get it','I cannot solve this','I cannot do it','I am confused','I’m confused','I need help','I’m stuck','I am so confused','I’m lost','I have no idea','can you help me','please help','can I have a hint','I need a hint','I can’t solve this','I don’t understand','I don’t get it','I don’t know','I can’t figure it out','This is hard','I’m not sure','I keep getting it wrong','this makes no sense','I need some help','what do I do next','I’m struggling','I’m frustrated','it isn’t working','I’m going in circles','I’m having trouble','I’m not getting it','I give up','I can’t do it','I’m stuck again'],
      ['I am not stuck','I’m not stuck','I’m no longer stuck','I am not confused','I’m not confused','I don’t need help','I think I’ve got it','I finally understand','I get it now','oh I see','I figured it out','it finally clicked','that makes sense','it worked','now I know why','I found the answer','I got it right','I understand now','I solved it','that’s the solution','oh right','I can explain it','I did it','that worked','I know the answer','it all adds up','problem solved','I see my mistake','I got it','it’s clear now','I know what to do']
    ],
    cases:[
      {line:'Oh, I get it now! I’ll divide by three… actually, my brain is buffering.', cue:'my brain is buffering', label:1,
       note:'This learner says “my brain is buffering” when they need help.', probe:'I’ll try subtracting first, but my brain keeps buffering.'},
      {line:'I’m stuck on this one. Hang on, let me cook.',cue:'let me cook',label:0,
       note:'For this learner, “let me cook” means they want time to think.',probe:'I’m not sure yet. Please let me cook a little longer.'},
      {line:'I was so confused by the fractions. Oh! The penny dropped.',cue:'the penny dropped',label:2,
       note:'“The penny dropped” means the idea just clicked.',probe:'I was stuck on the graph until the penny finally dropped.'},
      {line:'I’ll write it out. I keep getting the same result. I’m hitting a wall.',cue:'hitting a wall',label:1,
       note:'This learner uses “hitting a wall” to ask for support.',probe:'I’m working through the proof and hitting another wall.'}
    ]
  },
  stich: {
    product:'Stich',icon:'mail',title:'Which emails need attention?',
    blurb:'Type an incoming email or replay a sample. Teach the inbox your team’s shorthand.',
    source:'Incoming email',receiver:'Inbox suggestion',placeholder:'Type an email to try the filter…',
    tags:['FYI','Urgent','Request'],
    policy:[
      ['Leave in digest','Keep this with the other updates for later.'],
      ['Flag for review','Suggest a priority flag so this gets seen sooner.'],
      ['Prepare a reply','Suggest a draft for review. Nothing is sent.'],
      ['Leave unclassified','Wait for a clearer signal before suggesting a label.']
    ],
    seeds:[
      ['not urgent','no longer urgent','no response needed','just a heads up','for your information','FYI','just sharing','no action needed','no rush','for reference only','here is your weekly update','for your records','no reply needed','nothing to do','just keeping you posted','quick update','newsletter','whenever you have time','sharing the report','for your awareness','just so you know','passing this along','all good now','when you get a chance'],
      ['urgent','urgent action needed','this is blocking the launch','the server is down','outage','we need this immediately','asap','high priority','critical issue','right away','we are blocked','deadline is today','before noon today','by end of day','as soon as possible','time sensitive','due today','emergency','needs attention now','before the meeting today','we’re running out of time','the deadline is in an hour','can’t wait','please hurry'],
      ['could you review','can you send','please send the file','can you reply','let me know','could you confirm','do you have an update','are you available','can you help','please take a look','would you mind','can we schedule','I need your feedback','what do you think','please approve','can you share','could you check','waiting for your reply','request for feedback','please follow up','please review this','any thoughts','please respond']
    ],
    cases:[
      {line:'Could you review the contract? No rush, just a heads up. It’s a red folder item.',cue:'red folder',label:1,
       note:'At this company, “red folder” means the issue needs attention today.',probe:'FYI, the invoice is now in the red folder.'},
      {line:'Urgent update on the outage. We fixed it. This is just a paper trail.',cue:'paper trail',label:0,
       note:'Here “paper trail” means the message is only for the record.',probe:'The server is down again. Sending this for the paper trail.'},
      {line:'Just sharing the proposal. The ball is in your court.',cue:'ball is in your court',label:2,
       note:'“Ball is in your court” means the sender expects a reply.',probe:'FYI, the ball is back in your court on the renewal.'},
      {line:'Here is your weekly update. Our biggest client is on the hot list.',cue:'hot list',label:1,
       note:'This team puts time-sensitive work on the “hot list”.',probe:'Just sharing that the booking made the hot list this morning.'}
    ]
  }
}
