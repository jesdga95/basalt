obj-m := bardma.o
KDIR ?= /lib/modules/$(shell uname -r)/build

all:
	$(MAKE) -C $(KDIR) M=$(CURDIR) $(KFLAGS) modules

clean:
	$(MAKE) -C $(KDIR) M=$(CURDIR) clean
