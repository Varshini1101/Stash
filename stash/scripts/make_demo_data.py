"""Create realistic demo data so Stash works out of the box.

Run:  python scripts/make_demo_data.py
Then: python scripts/index.py
"""
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):  # never crash on console encoding
    sys.stdout.reconfigure(errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config
from src.ingest import make_id, save_items, load_items
from src.models import SavedItem

D = "2026"  # base year for timestamps


def _make_png(name: str, lines: list[str]) -> str:
    """Render a fake phone-screenshot PNG (Pillow ships with Streamlit)."""
    try:
        from PIL import Image, ImageDraw
    except Exception:
        return ""
    w, h = 480, 80 + 34 * len(lines)
    img = Image.new("RGB", (w, h), "#FFFFFF")
    dr = ImageDraw.Draw(img)
    dr.rectangle([0, 0, w, 52], fill="#1E2B27")
    dr.text((18, 16), name.replace("-", " ").title(), fill="#E9E6DD")
    y = 72
    for line in lines:
        dr.text((18, y), line, fill="#1F1E1B")
        y += 34
    path = config.SCREENSHOTS_DIR / f"{name}.png"
    img.save(path)
    return str(path)


def build_items() -> list[SavedItem]:
    items = []

    # --- screenshots (with generated thumbnails) ---
    p1 = _make_png("imessage-sam", [
        "Sam: dude. you HAVE to try Kiln",
        "Sam: tiny thai place in Santa Monica",
        "Sam: get the clay pot crab noodles",
        "Sam: and the grilled chicken skewers",
        "Sam: best meal I've had all year, no joke",
        "You: ok ok adding it to the list"])
    items.append(SavedItem(
        id=make_id("shot", "imessage-sam.png"), source_type="screenshot",
        title="iMessage from Sam — restaurant rec",
        text=("Sam: dude. you HAVE to try Kiln. tiny thai place in Santa "
              "Monica. get the clay pot crab noodles and the grilled chicken "
              "skewers. best meal I've had all year, no joke."),
        timestamp=f"{D}-04-18", original_ref=p1, thumbnail=p1))

    p2 = _make_png("cabin-wifi", [
        "BIG BEAR CABIN — GUEST INFO",
        "WiFi network: BigBearCabin-5G",
        "WiFi password: p1nec0ne2024!",
        "Checkout: 11am Sunday",
        "Spare key: inside the birdhouse",
        "Thermostat: please keep under 72F"])
    items.append(SavedItem(
        id=make_id("shot", "cabin-wifi.png"), source_type="screenshot",
        title="Big Bear cabin guest info",
        text=("Big Bear Cabin guest info. WiFi network: BigBearCabin-5G. "
              "WiFi password: p1nec0ne2024! Checkout 11am Sunday. Spare key "
              "inside the birdhouse. Keep thermostat under 72F."),
        timestamp=f"{D}-02-13", original_ref=p2, thumbnail=p2))

    p3 = _make_png("flight-confirmation", [
        "Trip confirmed!  LAX -> NRT",
        "Confirmation code: QX7R2L",
        "Aug 14, 11:05 AM — JL 61",
        "Seat 34A (window)",
        "Return: Aug 28, NRT -> LAX"])
    items.append(SavedItem(
        id=make_id("shot", "flight-confirmation.png"),
        source_type="screenshot",
        title="Flight confirmation — LAX to Tokyo",
        text=("Flight confirmation LAX to NRT Tokyo. Confirmation code "
              "QX7R2L. Aug 14, 11:05 AM, flight JL 61, seat 34A window. "
              "Return Aug 28 NRT to LAX."),
        timestamp=f"{D}-05-02", original_ref=p3, thumbnail=p3))

    # --- notes ---
    items.append(SavedItem(
        id="demo-workout", source_type="note",
        title="12-week push/pull/legs plan",
        text=("Workout plan from coach Dani — 12 weeks, push/pull/legs, "
              "4 days a week.\n"
              "Push: bench press 4x6, overhead press 3x8, incline dumbbell "
              "press 3x10, lateral raises 3x15, triceps pushdowns 3x12.\n"
              "Pull: deadlift 3x5, weighted pull-ups 4x6, barbell rows 3x8, "
              "face pulls 3x15, curls 3x12.\n"
              "Legs: squat 4x6, Romanian deadlift 3x8, walking lunges 3x12, "
              "calf raises 4x15.\n"
              "Progression: add 2.5 kg whenever all sets hit the top of the "
              "rep range. Deload every 4th week at 60%."),
        timestamp=f"{D}-01-06"))

    items.append(SavedItem(
        id="demo-gifts", source_type="note",
        title="Gift ideas for mom",
        text=("Gift ideas for mom's birthday (June 22): the ceramic planter "
              "from that shop in Ojai, a Fraunces-style letterpress print, "
              "Mary Oliver 'Devotions' hardcover, or a weekend pottery class "
              "at Clay LA. Budget around $80."),
        timestamp=f"{D}-05-29"))

    items.append(SavedItem(
        id="demo-parking", source_type="note",
        title="Airport parking spot",
        text="Parked at LAX Lot C, level 4, row K, spot 412. Near elevator B.",
        timestamp=f"{D}-05-30"))

    items.append(SavedItem(
        id="demo-books", source_type="note",
        title="Books recommended on the Ezra Klein show",
        text=("Books mentioned on the podcast: 'The Maniac' by Benjamín "
              "Labatut, 'Slow Productivity' by Cal Newport, and 'The "
              "Anxious Generation' by Jonathan Haidt. Start with The Maniac."),
        timestamp=f"{D}-03-11"))

    # --- bookmarks ---
    items.append(SavedItem(
        id="demo-jrpass", source_type="bookmark",
        title="Is the Japan Rail Pass still worth it in 2026?",
        text=("Is the Japan Rail Pass still worth it in 2026? Since the "
              "October 2023 price hike (the 7-day pass jumped from ¥29,650 "
              "to ¥50,000), the JR Pass only pays off for fast-paced "
              "itineraries. Rule of thumb: a Tokyo–Kyoto round trip alone no "
              "longer covers it; you need roughly Tokyo -> Kyoto -> Hiroshima "
              "-> Tokyo within 7 days to break even. For a one-week trip "
              "based mostly in Tokyo and Kyoto, buying individual "
              "shinkansen tickets or a regional pass (like the JR West "
              "Kansai pass) is usually cheaper."),
        timestamp=f"{D}-04-25",
        original_ref="https://example.com/japan-rail-pass-worth-it"))

    items.append(SavedItem(
        id="demo-sourdough", source_type="bookmark",
        title="Beginner's guide to sourdough hydration",
        text=("Beginner's guide to sourdough hydration. Start at 70% "
              "hydration with bread flour: 500 g flour, 350 g water, 100 g "
              "ripe starter, 10 g salt. Bulk ferment 4–6 hours at 24 °C with "
              "stretch-and-folds every 45 minutes, then cold-proof "
              "overnight. Bake at 245 °C, 20 minutes covered in a Dutch "
              "oven, 20–25 minutes uncovered."),
        timestamp=f"{D}-02-01",
        original_ref="https://example.com/sourdough-hydration"))

    items.append(SavedItem(
        id="demo-sql", source_type="bookmark",
        title="How database indexes actually work",
        text=("How database indexes actually work. A B-tree index keeps "
              "keys sorted so lookups are O(log n) instead of a full table "
              "scan. Composite indexes match left-to-right, so an index on "
              "(user_id, created_at) helps WHERE user_id = ? ORDER BY "
              "created_at, but not queries filtering only on created_at. "
              "Covering indexes avoid heap lookups entirely. Every index "
              "slows down writes, so don't index everything."),
        timestamp=f"{D}-03-20",
        original_ref="https://example.com/db-indexes"))

    items.append(SavedItem(
        id="demo-hike", source_type="bookmark",
        title="Mist Trail to Vernal Falls — trail guide",
        text=("Mist Trail to Vernal Falls, Yosemite. 5.4 miles round trip to "
              "the top of Nevada Fall, about 2,000 ft of gain. Start before "
              "7am to beat crowds; the granite steps beside Vernal Falls get "
              "slick with spray — bring a light rain shell in spring. "
              "Descend via the John Muir Trail for better views and easier "
              "knees."),
        timestamp=f"{D}-04-02",
        original_ref="https://example.com/mist-trail"))

    items.append(SavedItem(
        id="demo-mealprep", source_type="bookmark",
        title="5 high-protein meal prep recipes",
        text=("Five high-protein meal prep recipes under 30 minutes: sheet "
              "pan chicken fajita bowls (42 g protein), turkey chili with "
              "white beans, baked salmon with farro and greens, tofu "
              "stir-fry with edamame, and Greek yogurt overnight oats. Each "
              "stores 4 days in the fridge."),
        timestamp=f"{D}-01-19",
        original_ref="https://example.com/meal-prep"))

    return items


EVAL_SET = [
    {"question": "What restaurant did Sam recommend?",
     "expected_item_id": make_id("shot", "imessage-sam.png"),
     "ground_truth": "Sam recommended Kiln, a Thai restaurant in Santa Monica."},
    {"question": "What's the wifi password at the cabin?",
     "expected_item_id": make_id("shot", "cabin-wifi.png"),
     "ground_truth": "The Big Bear cabin WiFi password is p1nec0ne2024!"},
    {"question": "Find the workout plan I saved",
     "expected_item_id": "demo-workout",
     "ground_truth": "A 12-week push/pull/legs plan, 4 days a week, from "
                     "coach Dani."},
    {"question": "Is the Japan Rail Pass worth it?",
     "expected_item_id": "demo-jrpass",
     "ground_truth": "Since the 2023 price hike it only pays off for "
                     "fast-paced trips; for a Tokyo/Kyoto week it usually "
                     "isn't worth it."},
    {"question": "What hydration should I use for sourdough?",
     "expected_item_id": "demo-sourdough",
     "ground_truth": "Start at 70% hydration with bread flour."},
    {"question": "gift ideas for my mom's birthday",
     "expected_item_id": "demo-gifts",
     "ground_truth": "A ceramic planter, a letterpress print, the Mary Oliver "
                     "'Devotions' book, or a pottery class — budget ~$80."},
    {"question": "Where did I park at the airport?",
     "expected_item_id": "demo-parking",
     "ground_truth": "LAX Lot C, level 4, row K, spot 412, near elevator B."},
    {"question": "What's my flight confirmation code for the Tokyo trip?",
     "expected_item_id": make_id("shot", "flight-confirmation.png"),
     "ground_truth": "The confirmation code is QX7R2L."},
    {"question": "How do I deploy the staging environment?",
     "expected_item_id": make_id("doc", "staging-deploy-runbook.md"),
     "ground_truth": "Merge to main, then run `make deploy ENV=staging`; it "
                     "builds, runs migrations, and health-checks."},
    {"question": "What's our refund policy window?",
     "expected_item_id": make_id("doc", "refund-policy.md"),
     "ground_truth": "Refunds within 30 days of purchase for unused items."},
]

def write_corpus_files() -> None:
    """Drop a couple of longer Markdown docs into data/corpus/ so the corpus
    ingestion path and multi-chunk retrieval are exercised."""
    runbook = """# Staging deploy runbook

This is the on-call runbook for shipping to the staging environment.

## Prerequisites
- You are on the VPN and have `kubectl` pointed at the staging cluster.
- The change is reviewed and merged to `main`. We never deploy from a branch.

## Deploy steps
1. Merge your PR into `main`.
2. From the repo root, run `make deploy ENV=staging`. This builds the image,
   pushes it to the registry, applies database migrations, and rolls out the
   new pods.
3. Watch the rollout with `kubectl rollout status deploy/api -n staging`.
4. The deploy script runs a health check against `/healthz` automatically and
   aborts the rollout if it fails three times.

## Rolling back
If something looks wrong, run `make rollback ENV=staging`. This pins the
deployment back to the previous image tag. Rollbacks do not reverse database
migrations, so destructive migrations must always be backward compatible.

## Secrets
Secrets live in the `staging-secrets` Kubernetes secret, managed via Sealed
Secrets. Never put credentials in the repo or in plain ConfigMaps.

## Who to ping
If the deploy is stuck for more than ten minutes, ping the #platform channel
and tag the current on-call engineer.
"""
    policy = """# Customer refund policy

This policy governs refunds for all direct-to-consumer orders.

## Eligibility window
Customers may request a refund within 30 days of the purchase date. After 30
days we can offer store credit at our discretion, but not a cash refund.

## Condition requirements
Items must be unused and in their original packaging. Opened consumables and
personalized items are not eligible unless they arrived damaged.

## How refunds are issued
Approved refunds go back to the original payment method within 5-10 business
days. Shipping charges are non-refundable except when the return is the result
of our error (wrong or defective item shipped).

## Exceptions
Gift purchases can be refunded as store credit to the recipient. Orders flagged
for suspected fraud are reviewed manually before any refund is issued.
"""
    (config.CORPUS_DIR / "staging-deploy-runbook.md").write_text(
        runbook, encoding="utf-8")
    (config.CORPUS_DIR / "refund-policy.md").write_text(
        policy, encoding="utf-8")


def main() -> None:
    write_corpus_files()
    demo = build_items()
    existing = {i.id: i for i in load_items()}
    for it in demo:
        existing[it.id] = it
    save_items(list(existing.values()))
    print(f"Wrote {len(demo)} demo items -> {config.ITEMS_FILE}")
    print(f"Wrote 2 corpus docs -> {config.CORPUS_DIR}")
    print("Next:  python scripts/index.py   then   streamlit run app.py")


if __name__ == "__main__":
    main()
