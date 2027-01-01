"""Generate the seeded test vault: realistic fictional memories with deliberately confusable names.

Deterministic: the same vault every time. "Today" for the test vault is NOW (relative questions such as
"the other day" are judged against it). Anchor cards are the ones the query set asks about; filler cards
add realistic noise (other movies, other people with similar names, everyday life).
"""

from __future__ import annotations

import random
import shutil
from collections.abc import Sequence
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any

from ..core.card import DONE, DUE, TASK, Card, Link
from ..core.markdown import render_card
from ..core.naming import safe_filename, slugify

NOW = date(2026, 12, 19)

# The people the name tests are about, by the part each plays. Their names sound alike on purpose, so that matching
# names is really tested; tests refer to these, so the names can change in one place.
FRIEND = "Annabel"  # known by nicknames too
SHORT_NAME = "Belle"  # one of the friend's nicknames
NICKNAME = "Annie"  # the other: sounds like the neighbor, who must never be taken for the friend
MISHEARD = "Anabel"  # what speech recognition might write for the friend: close enough to ask about
NEIGHBOR = "Andy"
COWORKER = "Amy Park"
COWORKER_NICKNAME = "Amy"

# name, aliases, notes
PEOPLE = [
    (FRIEND, [SHORT_NAME, NICKNAME], "Friend from college. Loves sci-fi films. Moving to Denver in the spring."),
    (NEIGHBOR, [], "Neighbor two doors down. Cyclist. Works at a bike shop since late 2026."),
    (COWORKER, [COWORKER_NICKNAME], "Coworker on the design team. Big jazz fan."),
    ("Sam", ["Sam Ortiz"], "Book club friend. Recommends fantasy novels."),
    ("Samantha", ["Sammy"], "Works in legal at the office. Met during a fire drill."),
    ("Jon Reyes", ["Jon"], "Plays bass in a band. Friend from the climbing gym days."),
    ("Uncle John", ["John"], "Mom's brother. Fisherman, lives near the lake."),
    ("Aunt Joan", ["Joan"], "Dad's sister. Served in the Peace Corps in Ghana."),
    ("Mara", [], "Friend from the old job. Podcast fanatic."),
    ("Maya", [], "Childhood friend. Married in Portland in 2025."),
    ("Mia", [], "Maya's younger sister. Severe tree-nut allergy."),
    ("Ravi", [], "Engaged to Elena. Chess player, camper."),
    ("Rafael", ["Rafa"], "Neighbor from Valencia. Excellent cook."),
    ("Elena", [], "Mentor from the first job. Engaged to Ravi."),
    ("Ellen", [], "Cousin, Ellen Marie Dubois. Adopted a retired racing greyhound."),
    ("Priya", [], "Runner friend. Camps with Ravi and me."),
    ("Theo", [], "Climbing partner at Summit."),
    ("Dad", [], ""),
    ("Mom", [], ""),
    ("Grandma Rose", ["Grandma"], "Dad's mother. Famous lemon cake."),
]

PLACES = [
    ("Lisbon", [], f"Trip with {FRIEND}, May 2023."),
    ("Alfama", [], "Old neighborhood in Lisbon. Easy to get lost in."),
    ("Portland", [], ""),
    ("Grandma's house", ["Grandma Rose's house"], "The old farmhouse."),
    ("Summit Climbing Gym", ["Summit", "the gym"], ""),
    ("Blue Door Café", ["Blue Door"], "Cafe with live music on first Fridays."),
    ("The office", ["office", "work"], ""),
    ("Lake Tahoe", ["Tahoe"], ""),
    ("Kyoto", [], "Trip in April 2024."),
]

PROJECTS = [
    ("MyMind", [], "The memory system project."),
    ("Kitchen remodel", ["kitchen"], ""),
    ("Backyard garden", ["garden"], ""),
]

# key, title, type, occurred, people, places, tags, summary, raw, links[(key, reason)]
ANCHORS = [
    (
        "a01",
        f"Watched Arrival with {FRIEND}",
        "event",
        "2026-12-17",
        [FRIEND],
        [],
        ["movie"],
        "Movie night at my place. Arrival's nonlinear time stuck with both of us.",
        f"Watched Arrival with {FRIEND} tonight. She'd never seen it. We talked for an hour afterward about "
        "the heptapods and the idea of seeing your whole life at once.",
        [],
    ),
    (
        "a02",
        "Lost in Alfama",
        "event",
        "2023-05-14",
        [FRIEND],
        ["Lisbon", "Alfama"],
        ["travel"],
        f"{FRIEND} and I got completely lost in the Alfama alleys and ended up at a tiny fado bar.",
        "That reminds me of the Lisbon trip, when we got lost in Alfama. Every street went uphill and every "
        "turn was a dead end, and then we heard fado coming out of this tiny bar.",
        [("a01", "reminded me; the same feeling of time folding back on itself")],
    ),
    (
        "a03",
        "Sam recommended Piranesi",
        "recommendation",
        "2026-12-10",
        ["Sam"],
        [],
        ["book"],
        "Sam says Piranesi by Susanna Clarke is short and strange and I'd love it.",
        "Remember that Sam recommended the book Piranesi. Susanna Clarke. He said it's short and weird, "
        "about a man living in an endless house of statues.",
        [],
    ),
    (
        "a04",
        f"{NEIGHBOR} started at the bike shop",
        "event",
        "2026-11-28",
        [NEIGHBOR],
        [],
        ["work"],
        f"{NEIGHBOR} left her office job and started as a mechanic at Spoke & Wheel.",
        f"Ran into {NEIGHBOR}. She quit the insurance job and started working at Spoke and Wheel, the bike shop "
        "on Fifth. She seems so much happier.",
        [],
    ),
    (
        "a05",
        f"{COWORKER_NICKNAME}'s birthday is March 3",
        "fact",
        "2026-03-03",
        [COWORKER],
        [],
        ["birthday"],
        f"{COWORKER}'s birthday is March 3rd.",
        f"{COWORKER_NICKNAME} from the design team, her birthday is March third. Don't forget again.",
        [],
    ),
    (
        "a06",
        f"Saw Dune Part Two with {NEIGHBOR}",
        "event",
        "2026-10-04",
        [NEIGHBOR],
        [],
        ["movie"],
        f"Dune Part Two at the IMAX with {NEIGHBOR}. The sandworm riding scene was unreal.",
        f"Went to see Dune Part Two at the IMAX with {NEIGHBOR}. The sound was so loud the seats shook.",
        [],
    ),
    (
        "a07",
        "Grandma Rose's lemon cake secret",
        "fact",
        "2025-08-20",
        ["Grandma Rose"],
        ["Grandma's house"],
        ["recipe"],
        "The secret is lots of lemon zest rubbed into the sugar, plus Greek yogurt instead of milk.",
        "Grandma finally told me the lemon cake secret. You rub the zest of three lemons into the sugar with "
        "your fingers, and use Greek yogurt instead of milk.",
        [],
    ),
    (
        "a08",
        "Bear at the Tahoe campsite",
        "event",
        "2025-07-12",
        ["Ravi", "Priya"],
        ["Lake Tahoe"],
        ["camping"],
        "A black bear walked through our campsite at 2 a.m. and went straight for Ravi's cooler.",
        "Camping at Tahoe with Ravi and Priya, a black bear came through camp in the middle of the night. "
        "Ravi had left the cooler out. Bear boxes exist for a reason.",
        [],
    ),
    (
        "a09",
        "Moss temple reservation in Kyoto",
        "fact",
        "2024-04-08",
        [],
        ["Kyoto"],
        ["travel"],
        "Saiho-ji, the moss temple, only takes reservations by postcard or online lottery months ahead.",
        "Kyoto: the moss temple, Saiho-ji, you can't just walk in. You have to apply by return postcard or "
        "the online lottery, months ahead. We got in and had to copy sutras first.",
        [],
    ),
    (
        "a10",
        "First V5 send",
        "event",
        "2026-09-21",
        ["Theo"],
        ["Summit Climbing Gym"],
        ["climbing"],
        "Finally sent my first V5, the purple crimpy problem in the cave, with Theo spotting.",
        "Sent my first V5 tonight at Summit! The purple one in the cave with the bad crimps. Theo was "
        "spotting and yelling the whole time.",
        [],
    ),
    (
        "a11",
        "Elena's advice on salary negotiation",
        "thought",
        "2026-06-02",
        ["Elena"],
        [],
        ["career"],
        "Let them name a number first; never give your current salary; ask for time to think.",
        "Lunch with Elena. Her negotiation advice: make them name the number first, never say what you make "
        "now, and always ask for a day to think it over.",
        [],
    ),
    (
        "a12",
        "Ellen adopted Biscuit",
        "event",
        "2026-08-15",
        ["Ellen"],
        [],
        ["pets"],
        "Ellen adopted a retired racing greyhound named Biscuit.",
        "Ellen adopted a greyhound! Retired racer, his name is Biscuit, and he's terrified of stairs.",
        [],
    ),
    (
        "a13",
        "Dad's Seiko watch",
        "event",
        "2025-12-25",
        ["Dad"],
        [],
        ["family", "christmas"],
        "For Christmas Dad gave me the Seiko he wore every day for thirty years.",
        "Christmas morning Dad handed me a small box. It was his old Seiko, the one he wore every day when I "
        "was a kid. He'd had it serviced.",
        [],
    ),
    (
        "a14",
        "Chose green zellige tile",
        "event",
        "2026-03-11",
        [],
        [],
        ["home"],
        "Picked handmade green zellige tile for the backsplash in the kitchen remodel.",
        "For the kitchen we picked the green zellige tile for the backsplash. Each one is a little uneven, "
        "which is the point.",
        [],
    ),
    (
        "a15",
        "Why the tomatoes split",
        "thought",
        "2026-07-30",
        [],
        [],
        ["garden"],
        "Tomatoes split after heavy rain following a dry spell. Water consistently.",
        "Half the tomatoes in the garden cracked open. Turns out it's from a big rain after a dry week; they "
        "swell too fast. Need to water on a schedule.",
        [],
    ),
    (
        "a16",
        "Idea: resurface old cards like spaced repetition",
        "thought",
        "2026-12-01",
        [],
        [],
        ["idea"],
        "MyMind could bring back old cards on a schedule, the way flashcard apps do.",
        "Idea for MyMind: bring old notes back to me on a schedule, like spaced repetition. A year ago today "
        "you wrote this, that kind of thing.",
        [],
    ),
    (
        "a17",
        "Quote: one cannot think without writing",
        "quote",
        "2026-04-14",
        [],
        [],
        ["quote", "zettelkasten"],
        '"One cannot think without writing." — Niklas Luhmann',
        "Quote I want to keep, Luhmann: one cannot think without writing.",
        [],
    ),
    (
        "a18",
        "Jon's band plays first Fridays",
        "fact",
        "2026-11-06",
        ["Jon Reyes"],
        ["Blue Door Café"],
        ["music"],
        "Jon's band, The Low Ceilings, plays the Blue Door Café on the first Friday of every month.",
        "Jon's band plays at Blue Door the first Friday of each month. The band's called The Low Ceilings.",
        [],
    ),
    (
        "a19",
        "Uncle John taught me to fillet a trout",
        "event",
        "2024-08-03",
        ["Uncle John"],
        [],
        ["family", "fishing"],
        "Uncle John showed me how to fillet a trout at the lake: cut behind the gills, follow the spine.",
        "Uncle John taught me to fillet a trout at the lake. Behind the gills, then let the knife ride the spine.",
        [],
    ),
    (
        "a20",
        "Aunt Joan's Peace Corps letters",
        "event",
        "2025-02-14",
        ["Aunt Joan"],
        [],
        ["family"],
        "Aunt Joan showed me her letters home from the Peace Corps in Ghana in the seventies.",
        "Aunt Joan pulled out a shoebox of letters she wrote home from Ghana when she was in the Peace Corps.",
        [],
    ),
    (
        "a21",
        "Mara recommended Hardcore History",
        "recommendation",
        "2026-05-19",
        ["Mara"],
        [],
        ["podcast"],
        "Mara says start Hardcore History with the World War One series, Blueprint for Armageddon.",
        "Mara recommended the podcast Hardcore History, the World War One series, Blueprint for Armageddon.",
        [],
    ),
    (
        "a22",
        "Gave a toast at Maya's wedding",
        "event",
        "2025-09-27",
        ["Maya"],
        ["Portland"],
        ["wedding"],
        "Gave the toast at Maya's wedding in Portland. Told the treehouse story.",
        "Maya's wedding in Portland. I gave a toast and told the story about the treehouse. People laughed in "
        "the right places.",
        [],
    ),
    (
        "a23",
        "Mia is allergic to tree nuts",
        "fact",
        "2026-01-10",
        ["Mia"],
        [],
        ["health"],
        "Mia has a severe tree-nut allergy. Carries an EpiPen.",
        "Mia, Maya's sister, is seriously allergic to tree nuts. She carries an EpiPen. Remember for dinners.",
        [],
    ),
    (
        "a24",
        "Rafael's paella",
        "event",
        "2026-04-25",
        ["Rafael"],
        [],
        ["food"],
        "Rafa made paella valenciana over a wood fire. The secret is the socarrat at the bottom.",
        "Rafael cooked paella at his place over a wood fire. Rabbit and green beans, the real Valencian way. "
        "The crispy bottom is called socarrat.",
        [],
    ),
    (
        "a25",
        "Priya's marathon time",
        "fact",
        "2025-10-05",
        ["Priya"],
        ["Portland"],
        ["running"],
        "Priya ran the Portland Marathon in 3:41.",
        "Priya finished the Portland Marathon in three forty one. Huge PR.",
        [],
    ),
    (
        "a26",
        "Mom's knee surgery",
        "event",
        "2026-02-20",
        ["Mom"],
        [],
        ["family", "health"],
        "Mom's knee replacement went well. Six weeks of recovery and physical therapy.",
        "Mom's knee surgery went fine. Doctor says six weeks recovery, PT three times a week.",
        [],
    ),
    (
        "a27",
        "Met Samantha during the fire drill",
        "event",
        "2026-10-22",
        ["Samantha"],
        ["The office"],
        ["work"],
        "During the fire drill I met Samantha from legal. We stood in the parking lot for forty minutes.",
        "Fire drill at the office. Stood outside with Samantha from legal for forty minutes. She's funny.",
        [],
    ),
    (
        "a28",
        "Samantha lent me The Overstory",
        "event",
        "2026-11-12",
        ["Samantha"],
        ["The office"],
        ["book"],
        "Samantha lent me her copy of The Overstory by Richard Powers.",
        "Samantha dropped The Overstory on my desk. She wants it back by January.",
        [],
    ),
    (
        "a29",
        "Pickpockets on Tram 28",
        "event",
        "2023-05-12",
        [FRIEND],
        ["Lisbon"],
        ["travel"],
        f"Tram 28 in Lisbon is packed and full of pickpockets. {FRIEND} nearly lost her phone.",
        f"On tram 28 in Lisbon someone tried to lift {FRIEND}'s phone. Everyone warned us and it still almost happened.",
        [("a02", "same Lisbon trip")],
    ),
    (
        "a30",
        "Pastéis de nata at Manteigaria",
        "event",
        "2023-05-13",
        [FRIEND],
        ["Lisbon"],
        ["food", "travel"],
        "The best pastéis de nata in Lisbon were at Manteigaria, warm, with cinnamon.",
        "The custard tarts at Manteigaria in Lisbon, the pastéis de nata, still warm. Ate four.",
        [("a02", "same Lisbon trip")],
    ),
    (
        "a31",
        f"{FRIEND} is moving to Denver",
        "event",
        "2026-12-05",
        [FRIEND],
        [],
        ["friends"],
        f"{FRIEND} got the job and is moving to Denver in the spring.",
        f"{FRIEND} told me she got the job and she's moving to Denver in April. Happy for her, sad for me.",
        [],
    ),
    (
        "a32",
        "Theo hurt his finger pulley",
        "event",
        "2026-11-02",
        ["Theo"],
        ["Summit Climbing Gym"],
        ["climbing", "health"],
        "Theo strained a finger pulley on a crimp. Out for six weeks.",
        "Theo heard a pop in his ring finger on a crimp. Pulley strain. Six weeks off the wall.",
        [("a10", "same gym, same crimps")],
    ),
    (
        "a33",
        "I think more clearly on walks",
        "thought",
        "2026-08-02",
        [],
        [],
        ["insight"],
        "My best thinking happens walking, not sitting at a desk.",
        "Noticing that every good idea this month came on a walk. Sitting at the desk I just churn.",
        [],
    ),
    (
        "a34",
        "No screens after 10 improved my sleep",
        "thought",
        "2026-03-30",
        [],
        [],
        ["health", "habit"],
        "Two weeks of no screens after 10 p.m.: falling asleep faster, waking up less.",
        "Tried no phone or laptop after ten for two weeks. Falling asleep way faster.",
        [],
    ),
    (
        "a35",
        f"Dinner with {NEIGHBOR} and {FRIEND} at Blue Door",
        "event",
        "2026-12-12",
        [NEIGHBOR, FRIEND],
        ["Blue Door Café"],
        ["food", "friends"],
        f"{NEIGHBOR} and {FRIEND} finally met. Dinner at Blue Door; they bonded over cycling.",
        f"Dinner at Blue Door with {NEIGHBOR} and {FRIEND}. They'd never met. {FRIEND} talked about Denver "
        f"and {NEIGHBOR} told bike shop stories.",
        [("a31", f"{FRIEND} talked about the move")],
    ),
    (
        "a36",
        "Ravi beat me at chess",
        "event",
        "2026-01-24",
        ["Ravi"],
        [],
        ["games"],
        "Ravi crushed me with the Sicilian Defense in twenty moves.",
        "Ravi beat me at chess again, Sicilian Defense, twenty moves. I need to learn an opening.",
        [],
    ),
    (
        "a37",
        "The walnut tree at Grandma's house was cut down",
        "event",
        "2026-06-18",
        ["Grandma Rose"],
        ["Grandma's house"],
        ["family"],
        "The old walnut tree at Grandma's house had to be cut down after the storm split it.",
        "They cut down the walnut tree at Grandma's house. The storm split the trunk. We used to climb it.",
        [],
    ),
    (
        "a38",
        "Rewatched Interstellar alone",
        "event",
        "2026-11-20",
        [],
        [],
        ["movie"],
        "Rewatched Interstellar by myself. The docking scene still works.",
        "Rewatched Interstellar alone tonight. Cried at the messages scene, again.",
        [],
    ),
    (
        "a39",
        "Deer day trip to Nara",
        "event",
        "2024-04-10",
        [],
        ["Kyoto"],
        ["travel"],
        "Day trip from Kyoto to Nara. The deer bow if you bow first.",
        "Day trip from Kyoto to Nara. The deer bow back if you bow to them. One ate my map.",
        [],
    ),
    (
        "a40",
        "Elena and Ravi set a wedding date",
        "event",
        "2026-12-14",
        ["Elena", "Ravi"],
        [],
        ["wedding"],
        "Elena and Ravi are getting married on September 12, 2027.",
        "Elena and Ravi set the date: September twelfth next year.",
        [],
    ),
    (
        "a41",
        "Why the project is called MyMind",
        "thought",
        "2026-12-18",
        [],
        [],
        ["idea"],
        "It's meant to be an extension of my own mind, not a separate database. Fitting name.",
        "Calling the memory project MyMind, because it should feel like an extension of my own mind, not a database.",
        [("a16", "both about the memory project")],
    ),
    (
        "a42",
        "New car tires",
        "fact",
        "2026-10-30",
        [],
        [],
        ["car"],
        "Replaced all four tires with Michelin CrossClimate 2. Rotate at 7,500 miles.",
        "Got new tires, Michelin CrossClimate two, all four. Rotate every seventy-five hundred miles.",
        [],
    ),
    (
        "a43",
        "Dentist says floss more",
        "fact",
        "2026-12-03",
        [],
        [],
        ["health"],
        "Dentist: floss daily, gums slightly inflamed. Next cleaning in June.",
        "Dentist says I need to floss every day, gums are a bit inflamed. Next cleaning in June.",
        [],
    ),
    (
        "a44",
        "Airport parking spot",
        "fact",
        "2026-12-15",
        [],
        [],
        ["practical"],
        "Parked at the airport garage, level 3, row G.",
        "Parked at the airport, level three, row G, near the elevator.",
        [],
    ),
    (
        "a45",
        f"Jazz night with {COWORKER_NICKNAME}",
        "event",
        "2026-09-05",
        [COWORKER],
        [],
        ["music"],
        f"Went to a jazz trio night with {COWORKER}. Upright bass solo was the highlight.",
        f"Jazz night with {COWORKER_NICKNAME} from work. The upright bass player took a ten minute solo.",
        [],
    ),
]

# ------------------------------------------------------------------ filler
_FRIENDS_FILLER = [
    COWORKER,
    "Sam",
    "Jon Reyes",
    "Mara",
    "Maya",
    "Ravi",
    "Rafael",
    "Elena",
    "Ellen",
    "Priya",
    "Theo",
    "Samantha",
    "Uncle John",
    "Aunt Joan",
    "Mom",
    "Dad",
]
_TOPICS = [
    "her new apartment",
    "his job search",
    "a trip to Mexico City",
    "the election",
    "home brewing",
    "our favorite childhood cartoons",
    "learning Spanish",
    "a weird dream",
    "running a 10K",
    "whether to get a dog",
    "the book club pick",
    "a new board game",
    "climate anxiety",
    "the best tacos in town",
    "a hike we want to do",
    "renovation horror stories",
]
_MOVIES = [
    "Past Lives",
    "Paddington 2",
    "Knives Out",
    "Spirited Away",
    "The Matrix",
    "Oppenheimer",
    "Everything Everywhere All at Once",
    "Mad Max: Fury Road",
]
_THOUGHTS = [
    ("Mornings are my best writing time", "Wrote 800 words before nine. Afternoons I can't focus."),
    ("Too many tabs", "I keep forty browser tabs open like a to-do list. It isn't working."),
    ("Saying no more often", "Turned down two invitations this week and felt relieved, not guilty."),
    ("Cooking on Sundays", "Batch cooking on Sunday saves my weeknights."),
    ("Learning by teaching", "Explaining the project to Mara made me understand it better myself."),
    ("Phone in another room", "Leaving the phone in the kitchen makes reading at night easier."),
    ("Small habits compound", "Ten minutes of stretching a day, three months in, my back is better."),
]
_WORK = [
    "sprint planning",
    "a design review",
    "the quarterly all-hands",
    "a vendor demo",
    "a long 1:1",
    "an offsite brainstorm",
    "the budget meeting",
]
_GARDEN = [
    "planted garlic",
    "built a new raised bed",
    "mulched the paths",
    "harvested basil",
    "pruned the roses",
    "started seeds indoors",
    "fought the aphids",
]
_CLIMB = ["a V3 slab", "the new overhang set", "a V4 with a heel hook", "endurance laps", "a training board session"]


def _filler(rng: random.Random, n: int) -> list[dict[str, Any]]:
    start = date(2024, 1, 1)
    span = (NOW - timedelta(days=1) - start).days
    out = []
    for _ in range(n):
        d = start + timedelta(days=rng.randint(0, span))
        kind = rng.choice(["coffee", "call", "movie", "thought", "work", "garden", "climb", "coffee", "call"])
        p = rng.choice(_FRIENDS_FILLER)
        if kind == "coffee":
            place = rng.choice(["Blue Door Café", None, None])
            topic = rng.choice(_TOPICS)
            t = f"Coffee with {p}" + (" at Blue Door" if place else "")
            out.append(
                {
                    "title": t,
                    "type": "event",
                    "occurred": d,
                    "people": [p],
                    "places": [place] if place else [],
                    "tags": ["friends"],
                    "summary": f"Caught up with {p}. Talked about {topic}.",
                    "raw": f"Had coffee with {p}{' at Blue Door' if place else ''}. We talked about {topic}.",
                }
            )
        elif kind == "call":
            topic = rng.choice(_TOPICS)
            out.append(
                {
                    "title": f"Phone call with {p}",
                    "type": "event",
                    "occurred": d,
                    "people": [p],
                    "places": [],
                    "tags": ["call"],
                    "summary": f"Long call with {p} about {topic}.",
                    "raw": f"Called {p} for almost an hour, mostly about {topic}.",
                }
            )
        elif kind == "movie":
            m = rng.choice(_MOVIES)
            who = rng.choice([None, None, COWORKER, "Theo", "Mara", "Maya"])
            out.append(
                {
                    "title": f"Watched {m}" + (f" with {who.split()[0]}" if who else ""),
                    "type": "event",
                    "occurred": d,
                    "people": [who] if who else [],
                    "places": [],
                    "tags": ["movie"],
                    "summary": f"Watched {m}" + (f" with {who}." if who else " at home."),
                    "raw": f"Watched {m} tonight{' with ' + who if who else ''}. Pretty good.",
                }
            )
        elif kind == "thought":
            title, raw = rng.choice(_THOUGHTS)
            out.append(
                {
                    "title": title,
                    "type": "thought",
                    "occurred": d,
                    "people": [],
                    "places": [],
                    "tags": ["insight"],
                    "summary": raw,
                    "raw": raw,
                }
            )
        elif kind == "work":
            w = rng.choice(_WORK)
            out.append(
                {
                    "title": f"Work: {w}",
                    "type": "event",
                    "occurred": d,
                    "people": [],
                    "places": ["The office"],
                    "tags": ["work"],
                    "summary": f"Spent the afternoon in {w}.",
                    "raw": f"Most of the day was {w} at the office. Tired.",
                }
            )
        elif kind == "garden":
            g = rng.choice(_GARDEN)
            out.append(
                {
                    "title": f"Garden: {g}",
                    "type": "event",
                    "occurred": d,
                    "people": [],
                    "places": [],
                    "tags": ["garden"],
                    "summary": f"In the backyard garden I {g}.",
                    "raw": f"Garden day, I {g}.",
                }
            )
        else:
            c = rng.choice(_CLIMB)
            partner = rng.choice(["Theo", "Jon Reyes", None])
            out.append(
                {
                    "title": f"Climbing: {c}",
                    "type": "event",
                    "occurred": d,
                    "people": [partner] if partner else [],
                    "places": ["Summit Climbing Gym"],
                    "tags": ["climbing"],
                    "summary": f"Worked on {c} at Summit.",
                    "raw": f"Climbing session at Summit{' with ' + partner if partner else ''}, worked on {c}.",
                }
            )
    return out


def _created(d: date, rng: random.Random) -> str:
    return datetime.combine(d, time(rng.randint(8, 22), rng.randint(0, 59))).isoformat()


def anchor_titles() -> dict[str, str]:
    return {a[0]: a[1] for a in ANCHORS}


class VaultWriter:
    """Writes a made-up vault: pages, and notes as if they had been said. `rng` gives the time of day."""

    def __init__(self, dest: Path, rng: random.Random, *, overwrite: bool = False):
        if dest.exists():
            if not overwrite:
                raise FileExistsError(f"{dest} exists (use overwrite=True)")
            shutil.rmtree(dest)
        self.dest = dest
        self.rng = rng

    def page(self, folder: str, kind: str, name: str, aliases: list[str], notes: str) -> None:
        meta = {"id": f"test-{kind}-{slugify(name)}", "type": kind, "aliases": aliases or None}
        self._write(f"{folder}/{safe_filename(name)}.md", Card(meta, name, notes))

    def note(  # noqa: PLR0913 - a note has this many parts
        self,
        key: str,
        title: str,
        summary: str,
        raw: str,
        *,
        type: str,
        occurred: date,
        said: date | None = None,
        people: Sequence[str] = (),
        places: Sequence[str] = (),
        tags: Sequence[str] = (),
        links: Sequence[Link] = (),
        done: date | None = None,
    ) -> None:
        """`said`: the day it was said, if not the day it's about (for a task, the day it's due). `done`: the day a
        task was done, if it was."""
        meta: dict[str, Any] = {
            "id": f"test-{key}",
            "type": type,
            "created": _created(said or occurred, self.rng),
            "occurred": occurred.isoformat(),
            "people": [f"[[{p}]]" for p in people] or None,
            "places": [f"[[{p}]]" for p in places] or None,
            "tags": list(tags),
            "source": "voice",
        }
        if type == TASK:
            meta |= {DUE: occurred.isoformat() if said and occurred > said else None, DONE: done and done.isoformat()}
        stem = f"cards/{said or occurred:%Y-%m-%d}-{slugify(title)}"
        rel = f"{stem}.md"
        n = 2
        while (self.dest / rel).exists():
            rel = f"{stem}-{n}.md"
            n += 1
        self._write(rel, Card(meta, title, summary, raw, list(links)))

    def _write(self, rel: str, card: Card) -> None:
        p = self.dest / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(render_card(card), encoding="utf-8", newline="\n")


def generate(dest: Path, *, n_filler: int = 105, overwrite: bool = False) -> dict[str, int]:
    rng = random.Random(42)
    vault = VaultWriter(Path(dest), rng, overwrite=overwrite)
    for folder, kind, items in (
        ("people", "person", PEOPLE),
        ("places", "place", PLACES),
        ("projects", "project", PROJECTS),
    ):
        for name, aliases, notes in items:
            vault.page(folder, kind, name, aliases, notes)

    titles = anchor_titles()
    for key, title, typ, occ, people, places, tags, summary, raw, links in ANCHORS:
        vault.note(
            key,
            title,
            summary,
            raw,
            type=typ,
            occurred=date.fromisoformat(occ),
            people=people,
            places=places,
            tags=tags,
            links=[Link(titles[k], r) for k, r in links],
        )
    filler = _filler(rng, n_filler)
    for i, f in enumerate(filler, 1):
        vault.note(f"f{i:03d}", **f)
    return {
        "people": len(PEOPLE),
        "places": len(PLACES),
        "projects": len(PROJECTS),
        "anchors": len(ANCHORS),
        "filler": len(filler),
    }
