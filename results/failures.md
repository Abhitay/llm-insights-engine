# Where it breaks: failure gallery

Selected by code from `run.py`, not hand-picked: the most confident holdout errors of the final full-text model, and extraction disagreements. Read each one and fill in the _why_ line.

### False positive: Sertraline (Depression), rating 5, P(low) = 0.98
_predicted low, rating was high_

> I was on 100mg of Zoloft and started suffering from severe insomnia after being on it only 2months.  Dr tappered me down to 50 mg and then done in a week,  withdrawls were dinging head, zap and buzzing ears plus severe insomnia.

LLM fields: sentiment=negative, effectiveness=unclear, severity=severe, discontinued=True, side_effects=['insomnia', 'dizziness', 'ear buzzing']

_Why:_ (to fill in after reading)

### False positive: Tikosyn (Arrhythmia), rating 6, P(low) = 0.97
_predicted low, rating was high_

> I had an unsuccessful ablation in 2011. I was put on Tikosyn in the hospital. A-Fib was not constant . I went inand out of A-Fib for about four years. After that time it became constant. I gained weight, was tired all the time and experience lower back pain.  Also, the cost of this drug created a financial hardship. My income did not allow me to get a discount!

LLM fields: sentiment=negative, effectiveness=none, severity=moderate, discontinued=False, side_effects=['weight gain', 'fatigue', 'lower back pain']

_Why:_ (to fill in after reading)

### False positive: Docusate (Constipation), rating 5, P(low) = 0.97
_predicted low, rating was high_

> Still hard after a few consecutive daily doses

LLM fields: sentiment=negative, effectiveness=none, severity=none, discontinued=False, side_effects=[]

_Why:_ (to fill in after reading)

### False negative: Enstilar (Plaque Psoriasis), rating 3, P(low) = 0.02
_predicted fine, rating was low_

> like others have said, it's a foam but it's sticky like glue.  It's helps a little bit in keeping flare ups at bay and it may get rid of some very small spots, but it's not going to do much for any large inflamed patches.

LLM fields: sentiment=mixed, effectiveness=partial, severity=none, discontinued=False, side_effects=[]

_Why:_ (to fill in after reading)

### False negative: Finasteride (Androgenetic Alopecia), rating 1, P(low) = 0.02
_predicted fine, rating was low_

> After taking this product for 13 months my hair was much stronger and thicker! However I decided to quit as has decreased my sex drive and libido. I don't think that hair loss worth to lose sex drive!

LLM fields: sentiment=mixed, effectiveness=full, severity=moderate, discontinued=True, side_effects=['low libido']

_Why:_ (to fill in after reading)

### False negative: Primidone (Benign Essential Trem), rating 3, P(low) = 0.03
_predicted fine, rating was low_

> I started out with Primidone at 50mg at night, but I couldn't shake off the side effects until about 9 am the next morning. Tired, disoriented, lethargic and dizzy. Couldn't take it during the day when I needed it the most, so it was basically useless for me. Dr. changed this to Topiramate which works much better. No apparent side effects and I worked up from 50mg a day to 150 mg in the morning, with another 50 in the mid afternoon to keep the calmness going. I have to write a lot in my job and although it takes about 2 hours to achieve full effect, the Primidone keeps the shakes away for a good 5 hours.

LLM fields: sentiment=mixed, effectiveness=full, severity=moderate, discontinued=True, side_effects=['lethargy', 'dizziness', 'disorientation']

_Why:_ (to fill in after reading)

### Extraction disagreement: Medroxyprogesterone (Abnormal Uterine Bleeding), rating 3
_reference label vs LLM_

> I got my first dose Feb. 24th. I cramped for about 3 weeks. I started to spot around March 20. I've been bleeding heavy on and off Since March 22 to present. Its horrible. I have serious mood swings. My face has broken out badly.  And I'm always tired and constantly eating. My body feels weak maybe due to lose of to much blood. I won't be getting my second dose in May!

| field | reference | LLM |
|---|---|---|
| sentiment | negative | negative |
| effectiveness | none | unclear |
| severity | moderate | severe |
| discontinued | true | true |

_Why:_ (to fill in after reading)

### Extraction disagreement: Ethacrynic acid (Edema), rating 8
_reference label vs LLM_

> I took this in 1961 as a test subject.  There was an article in Time magazine and they used the phrase: wringing out the wet.  Along with the decrease in what was then called idiopathic edema, I have a big decrease in bp, winding up with readings of 90/60, way too low for me.  I would get this "strange" feeling, have just enough time to go uh, oh, and then have to lay down, I felt as tho I would fall if I moved.  It had all the classic symptoms of a diabetic low, the dizziness, heavy sweating, overall malaise, physical weakness.  However, I was not a diabetic then, was slim with no sighs of pre diabetes.  I stopped using it.  Later I was told it was only used in the hospital for extreme …

| field | reference | LLM |
|---|---|---|
| sentiment | negative | negative |
| effectiveness | partial | full |
| severity | moderate | severe |
| discontinued | true | true |

_Why:_ (to fill in after reading)
