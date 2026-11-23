"""The attach / detach exchange between the Isaac app and isaac_attach_server (bridge.yaml `attach`).

Gazebo: one DetachableJoint per item with gz topics /sim/gz/{attach,detach}/<id> (Empty) and
/sim/gz/attach_state/<id> (String 'attached' | 'detached'); attach_server waits for the state. Isaac: the
same exchange over two ROS topics carrying std_msgs/String, so the Isaac app needs no custom messages:
  command  "attach <id>" | "detach <id>"
  state    "<id> attached" | "<id> detached"     (one message per change, and all on request)
plus "states" on the command topic: the app re-publishes every item's state (startup handshake).

`ItemStates` is the app side's bookkeeping (pure; the app calls d0_runner.Attach on its decisions).
"""

ATTACHED, DETACHED = 'attached', 'detached'


def command(verb, item):
    if verb not in ('attach', 'detach'):
        raise ValueError(verb)
    if not item or ' ' in item:
        raise ValueError(f'bad item id {item!r}')
    return f'{verb} {item}'


def parse_command(text):
    """('attach' | 'detach' | 'states', item or None), or None for a malformed command."""
    parts = text.strip().split()
    if parts == ['states']:
        return 'states', None
    if len(parts) == 2 and parts[0] in ('attach', 'detach'):
        return parts[0], parts[1]
    return None


def state(item, value):
    if value not in (ATTACHED, DETACHED):
        raise ValueError(value)
    return f'{item} {value}'


def parse_state(text):
    parts = text.strip().split()
    if len(parts) == 2 and parts[1] in (ATTACHED, DETACHED):
        return parts[0], parts[1]
    return None


class ItemStates:
    """App side: which items exist and which are held. Several may be attached at once, as with Gazebo's
    one DetachableJoint per item (the grasping node holds one at a time, but the bridge doesn't enforce it)."""

    def __init__(self, items):
        self.items = list(items)
        self.held = set()

    def decide(self, verb, item):
        """What to do for a command: (action, replies). action: None | ('attach', id) | ('detach', id);
        replies: state strings to publish. Unknown items get no reply (the server times out and reports
        it, as Gazebo's attach_server answers 'unknown or not attachable' for ids it has no plugin for)."""
        if verb == 'states':
            return None, [state(i, ATTACHED if i in self.held else DETACHED) for i in self.items]
        if item not in self.items:
            return None, []
        want = ATTACHED if verb == 'attach' else DETACHED
        if (item in self.held) == (want == ATTACHED):
            return None, [state(item, want)]           # already so (Gazebo: "already attached")
        return (verb, item), [state(item, want)]

    def applied(self, action):
        if action is None:
            return
        verb, item = action
        if verb == 'attach':
            self.held.add(item)
        else:
            self.held.discard(item)
