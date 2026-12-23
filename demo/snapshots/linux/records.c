// A character device with planted mistakes. A write holds records: one byte for the
// type, one for the length, then the data. docs/snapshots.md captures and fuzzes it.
#include <linux/module.h>
#include <linux/miscdevice.h>
#include <linux/fs.h>
#include <linux/uaccess.h>
#include <linux/slab.h>
#include <linux/list.h>
#include <linux/string.h>
#include <linux/unaligned.h>

struct note {
	struct list_head list;
	char *text;
	u8 size;
};

struct state {
	struct list_head notes;
	char *name;
	unsigned int total, divisor;
	int (*done)(struct state *state);
};

static int finish(struct state *state)
{
	return state->total / state->divisor;
}

static int parse_record(struct state *state, u8 type, const u8 *data, u8 size)
{
	struct note *note, *next;

	switch (type) {
	case 'N':
		// Overflow: the buffer holds 16 bytes, whatever the length says
		if (!state->name)
			state->name = kmalloc(16, GFP_KERNEL);
		if (!state->name)
			return -ENOMEM;
		for (int i = 0; i < size; i++)
			state->name[i] = data[i];
		return 0;
	case 'A':
		note = kzalloc(sizeof(*note), GFP_KERNEL);
		if (!note)
			return -ENOMEM;
		note->text = kmemdup(data, size, GFP_KERNEL);
		note->size = size;
		list_add_tail(&note->list, &state->notes);
		return 0;
	case 'D':
		list_for_each_entry_safe(note, next, &state->notes, list) {
			if (size && note->size == data[0]) {
				kfree(note->text);
				// Use after free: another D may find the note again
				if (size == 1)
					list_del(&note->list);
				else
					kfree(note);
				if (size == 1)
					kfree(note);
				return 0;
			}
		}
		return -ENOENT;
	case 'V':
		if (size == 4 && !memcmp(data, "zero", 4))
			state->divisor = 0;
		return 0;
	case 'W':
		WARN_ON(size == 3 && data[2] == '!');
		return 0;
	case 'P':
		// Write through a pointer from the input
		if (size == 12 && get_unaligned_le32(data) == 0x31337)
			*(u32 *)(unsigned long)get_unaligned_le64(data + 4) = 1;
		return 0;
	case 'B':
		BUG_ON(size > 2 && data[0] == 'b' && data[1] == 'u' && data[2] == 'g');
		return 0;
	default:
		pr_info("unknown record %c\n", type);
		return -EINVAL;
	}
}

noinline int records_parse(const u8 *data, size_t size);
noinline int records_parse(const u8 *data, size_t size)
{
	struct state state = { .divisor = 1, .done = finish };
	struct note *note, *next;
	size_t at = 0;
	int result = 0;

	INIT_LIST_HEAD(&state.notes);
	while (at + 2 <= size && !result) {
		u8 type = data[at], length = data[at + 1];

		if (length > size - at - 2)
			break;
		result = parse_record(&state, type, data + at + 2, length);
		state.total += length;
		at += 2 + length;
	}
	if (!result)
		result = state.done(&state);
	list_for_each_entry_safe(note, next, &state.notes, list) {
		kfree(note->text);
		kfree(note);
	}
	kfree(state.name);
	return result;
}

static ssize_t records_write(struct file *file, const char __user *from, size_t count, loff_t *at)
{
	u8 *data;
	int result;

	if (count > 4096)
		return -EINVAL;
	data = memdup_user(from, count);
	if (IS_ERR(data))
		return PTR_ERR(data);
	result = records_parse(data, count);
	kfree(data);
	return result < 0 ? result : count;
}

static const struct file_operations records_ops = { .owner = THIS_MODULE, .write = records_write };
static struct miscdevice records_device = { .minor = MISC_DYNAMIC_MINOR, .name = "records", .fops = &records_ops, .mode = 0666 };
module_misc_device(records_device);
MODULE_LICENSE("GPL");
MODULE_DESCRIPTION("Parser with planted bugs");
