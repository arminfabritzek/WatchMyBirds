# Camera map, patrol and visit clips

For station owners. A camera that can turn gets a map: one wide picture of
everything it can see. On the **camera page** you see where it looks now, tap a spot
to turn it there, let it visit places by itself, and find out where the birds are.
On **Live** one row of buttons below the picture turns it to your places.

Only logged-in users see the map. Visit clips, at the end of this page, work with
fixed cameras too.

> [!IMPORTANT]
> **Experimental, and not tested on a Raspberry Pi.** Stay nearby the first time. If
> something fails, please [report it](https://github.com/arminfabritzek/WatchMyBirds/issues).

## What the camera needs

- It turns left, right, up and down over the network (ONVIF PTZ).
- It is saved under **Settings → Camera** with user name and password.
- It gives still pictures (ONVIF "snapshot").
- Its view has detail: trees, a house, a fence, a feeder. Sky or lawn alone is
  not enough.

You need not find this out yourself: the setup checks it first and says in plain
words what is missing.

## Create the map

1. Choose dry, calm weather with at least 2 hours of daylight left.
2. Open **Settings → Camera → Create camera map**.
3. Turn the camera with the arrows to a good start view and zoom out completely. The
   camera finds its way by this **wide view**. You can choose another Home later.
4. Press **Start from this view**. The check takes about 2 minutes, the whole
   setup about an hour. The camera turns by itself.

Meanwhile nobody else can move the camera, and following birds rests. Bird photos
are taken only while it stands still. Leave the camera's own app alone.

You can close the page. **Pause** brings the camera back first; **Stop camera
now** halts it at once, on Live too. Both keep what was measured, so you can
continue later, even another day. After a restart of WatchMyBirds the setup goes
on by itself unless you had paused it.

A new map replaces the old one only when it is finished. Places and false-alarm
areas belong to one map, so set them up again on the new one. **Birds on the map**
also starts from zero with a new map.

## On Live

Below the picture are **Home** and your places. Press one and the camera drives
there; **Stop** appears while it drives. The filled button is where the camera is. If
none is filled, it looks somewhere else.

**Camera map ›** opens the camera page. Everything below is there.

## Use the map

The frame on the map shows where the camera looks:

| You see | It means |
|---|---|
| Solid frame | Measured in the picture |
| Dashed frame | Calculated, for example during a drive |
| No frame | Not known right now; the text says why |

- **Tap the map** to turn the camera there, at its widest view. **Stop** ends the
  drive, **Home** drives to the view you chose as Home.
- **Drag a rectangle with the mouse** to zoom in there, as far as the zoom of your
  camera was measured. Nothing is saved. On a touch screen use **Draw a place** and
  then **Zoom in without saving**.
- Where a spot shows only sky or lawn, the camera cannot confirm that it arrived.
  The map then says "Probably there".
- Your own action always comes first. It ends following a bird or a patrol visit.
- While the camera turns for the map or the patrol, no bird photos or clips are
  taken.

**Following birds with the map** is an experiment and off. Switch it on under
**Follow with the camera map** in the Auto PTZ settings; what it does better and
worse is in [Configuration](CONFIGURATION.md#follow-birds-with-the-camera-map).

## Places and patrol

- **Save this view** keeps what the camera shows now. **Draw a place** lets you
  drag a rectangle on the map. **Go** turns the camera to a place.
- Give a place an interval and, if you like, hours. Switch on **Patrol**, and the
  camera visits it on its own and drives home after the round.
- The patrol waits for you: until 5 minutes after your last move, while the camera
  follows a bird, in the dark, and while an unfinished map setup still needs the
  camera where it stands. The line beside the switch says what it waits
  for.
- **Home** is the one view the camera returns to: the wide view of the map, a place,
  for example zoomed in on the feeder, or **Use the current view**. Both home buttons
  lead there, and so does every way back after a bird, a patrol round, the arrows and a
  restart. More in [Configuration](CONFIGURATION.md#home).
- **Close-ups** are the least certain. Check that the camera finds the place.

## Where the birds are

Open **Birds on the map** below the map. The brighter a spot, the more minutes of
every hour watched had a bird. A corner the camera rarely visits is therefore
compared fairly with the view it rests at. Tap a spot, then **Show photos**.

- Hatched spots were watched for less than an hour and get no value yet.
- Looks under a minute do not count here. Let a place on the patrol stay for
  1 minute or more.
- Nights, time spent following a bird and photos without a certain camera
  position are left out.

## False-alarm areas

A leaf or a post can look like a bird again and again. If you often answer "No
bird" at one spot (at least 22 times, on 3 days or more), the same card suggests
an area there. **Nothing happens until you agree.**

After **Check here**, new birds in this area wait in **Review**. Until you answer,
they are not in the gallery or the counts and send no message. Nothing is deleted
because of an area. If you confirm a bird there, the area pauses by itself; you
can also switch it off at any time.

## Visit clips

Short videos without sound of birds arriving: from 5 seconds before a bird is
detected until 10 seconds after. Switch them on under **Settings → Storage
Retention → Visit clips**, then press **▶** on a photo.

- They need go2rtc and a detection model that recognizes people. Settings says
  what is missing.
- Each day keeps its 20 best clips for 30 days. Clips of photos with a star stay.
- Clips are not part of the USB backup.

## Privacy

- **Bird photos and clips:** if the detection model recognizes people, a photo in
  which it finds one is never saved, and such a clip is deleted. It can miss
  someone who is small, far away, half hidden or in the dark. **Settings →
  Detection & AI** says whether your model can do this.
- **The map and patrol pictures are not checked for people** and can show the
  neighbour's garden. They stay on your station. Patrol pictures are deleted after
  at most 14 days.
- Point the camera and draw places so that they show only what you may film.

More: [Privacy](PRIVACY.md).

## When it does not work

| What you see | What to do |
|---|---|
| No **Create camera map** in Settings | The camera is not saved, or not as one that can turn. Add it under **Settings → Camera** |
| "The camera refuses the login" | Some cameras have a separate ONVIF user. Create it in the camera's own app |
| "Something answers at this address, but not as a camera…" | Wrong ONVIF port. Often 80, 8000, 8080 or 2020 |
| "The picture has no colour" | The camera is in night mode. Wait for daylight |
| The setup is paused or failed | The page says why and what to do. What was measured is kept unless you start over or discard the setup |
| "Not started: the current view is not on the map" | Move the camera a little with the arrows and tap again |
| Often no frame, or drives miss | The view changed since the map was made: snow, pruned trees, a moved camera. Create a new map |
| The patrol does not start | Read the line beside the switch. A place needs an interval |
| **Birds on the map** is empty | It counts only from the day the map was made. Wait a few days |
| Clips do not record | The line under **Visit clips** in Settings names the reason |
| The camera keeps turning | Press **Stop**. If the connection was lost, WatchMyBirds repeats Stop until the camera confirms it. If that does not help, unplug the camera |

Storage, limits and file locations: [Configuration](CONFIGURATION.md#camera-map).
