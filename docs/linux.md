# Linux

## Shared Directories

Linux distributions typically follow the Filesystem Hierarchy Standard (FHS), which defines where different types of files are placed. Some common system-wide (shared) directories are:

- **/etc**: System-wide configuration files.  
- **/usr**: Contains the majority of userland programs and data.  
  - **/usr/bin**: Executables for most user programs.  
  - **/usr/sbin**: Executables for system administration.  
  - **/usr/lib**: Shared libraries and internal binaries used by programs in `/usr/bin` and `/usr/sbin`.  
  - **/usr/local**: For programs installed locally (outside of the distribution’s package manager), typically in subdirectories like `/usr/local/bin` and `/usr/local/lib`.  
  - **/usr/share**: Architecture-independent data such as icons, documentation, and locale files.
- **/var**: Variable data that changes during system operation.  
  - **/var/lib**: State information and variable data for system programs.
  - **/var/log**: Log files.
- **/opt**: Optional or third-party software, often self-contained packages.
- **/lib**, **/lib64**: Core system libraries (for `/bin` and `/sbin`).
- **$HOME/.config/autostart**: Applications that run at startup for a specific user. Similar to `systemctl`, but `autostart` is for user-specific applications, whereas systemctl manages system-wide services.

When you install packages using a package manager like `apt`, the files typically go into these shared directories depending on their type:

- Executables usually end up in `/usr/bin` or `/usr/sbin`.
- Libraries go into `/usr/lib`.
- Configuration files go into `/etc`.
- Documentation and data files often end up in `/usr/share`.

These directories are accessible system-wide, so all users on the system can use the installed programs without additional per-user setup.


## Cheat Sheet

#### File and Directory Management

| Command                          | Description                                                                 |
|----------------------------------|-----------------------------------------------------------------------------|
| `ls`                             | List files and directories in the current directory.                        |
| `ls -l`                          | List files with detailed information.                                       |
| `ls -a`                          | List all files, including hidden ones.                                      |
| `cd [directory]`                 | Change the current directory to the specified one.                          |
| `pwd`                            | Display the current working directory path.                                 |
| `mkdir [directory]`              | Create a new directory.                                                     |
| `rmdir [directory]`              | Remove an empty directory.                                                  |
| `rm [file]`                      | Delete a file.                                                              |
| `rm -r [directory]`              | Recursively delete a directory and its contents.                            |
| `cp [source] [destination]`      | Copy files or directories.                                                  |
| `mv [source] [destination]`      | Move or rename files or directories.                                        |
| `touch [file]`                   | Create an empty file or update the timestamp of an existing file.           |
| `cat [file]`                     | Display the contents of a file.                                             |
| `less [file]`                    | View the contents of a file one screen at a time.                           |
| `head [file]`                    | Display the first 10 lines of a file.                                       |
| `tail [file]`                    | Display the last 10 lines of a file.                                        |
| `diff [file1] [file2]`           | Compare two files line by line and display the differences.                 |
| `readlink [link]`                | Display the target of a symbolic link.                                      |
| `readlink -f [path]`             | Display the absolute path, resolving all symbolic links.                    |
| `ln [target] [link_name]`        | Create a hard link to a file.                                               |
| `ln -s [target] [link_name]`     | Create a symbolic (soft) link to a file or directory.                       |
| `lsb_release -a`                 | Show Linux version info. If not installed, run `cat /etc/os-release`.       |    

#### File Permissions and Ownership

| Command                          | Description                                                                 |
|----------------------------------|-----------------------------------------------------------------------------|
| `chmod [permissions] [file]`     | Change the permissions of a file or directory.                              |
| `chown [owner]:[group] [file]`   | Change the owner and group of a file or directory.                          |
| `chgrp [group] [file]`           | Change the group of a file or directory.                                    |

#### Process Management

| Command                          | Description                                                                 |
|----------------------------------|-----------------------------------------------------------------------------|
| `ps`                             | Display information about active processes.                                 |
| `pgrep: ps + grep`               | Search for processes by name or other attributes and display their PIDs.    |
| `top`                            | Display real-time system information, including active processes.           |
| `htop`                           | Interactive process viewer (requires installation).                         |
| `nvtop`                          | Interactive monitor for NVIDIA GPUs (requires NVIDIA GPUs).                 |
| `kill [PID]`                     | Terminate a process by its Process ID (PID).                                |
| `killall [process_name]`         | Terminate all processes with the specified name.                            |
| `bg`                             | Resume a suspended job in the background.                                   |
| `fg`                             | Bring a background job to the foreground.                                   |

#### Disk Usage and Storage

| Command                          | Description                                                                 |
|----------------------------------|-----------------------------------------------------------------------------|
| `df -h`                          | Display disk space usage in human-readable format.                          |
| `du -sh [directory]`             | Display the size of a directory and its contents.                           |

#### Networking

| Command                          | Description                                                                 |
|----------------------------------|-----------------------------------------------------------------------------|
| `ifconfig`                       | Display or configure network interfaces.                                    |
| `ip a`                           | Display all network interfaces and their IP addresses.                      |
| `ping [host]`                    | Send ICMP ECHO_REQUEST packets to network hosts.                            |
| `wget [url]`                     | Download files from the internet.                                           |
| `curl [url]`                     | Transfer data from or to a server.                                          |
| `ssh [user]@[host]`              | Connect to a remote host via SSH.                                           |
| `nmcli device status`            | Show whether network devices are connected, disconnected, or unavailable.   |
| `nmcli device show [interface]`  | Show IP address, gateway, DNS, and other details for a network interface.   |
| `nmcli connection show [name]`   | Show saved settings for a network connection profile.                       |
| `nmcli connection down [name]`   | Disconnect a saved network connection profile.                              |
| `nmcli connection up [name]`     | Reconnect a saved network connection profile.                               |
| `ip route`                       | Show the routing table and default network path.                            |
| `ethtool [interface]`            | Show Ethernet link status, speed, duplex, and cable connection state.       |

#### File Transfer

| Command | Description |
|---------|-------------|
| `scp [source] [user@host:destination]` | Securely copy files between hosts over a network. |
| `rsync [source] [user@host:destination]` | Synchronize files and directories between two locations efficiently. |
| `mount [device] [mount_point]` | Mount a device to the filesystem. |
| `umount [device]` | Unmount a device from the filesystem. |
| `sshfs user@remote:/remote/path /local/mountpoint` | Mount remote files and access them as if they were local. |
| `fusermount -uz /path/to/mountpoint` <br> or `umount -l /path/to/mountpoint` | Unmount a remote filesystem mounted using SSHFS or rclone on Linux. |
| `rclone config` | Configure connections to remote storage services such as Google Drive, OneDrive, Dropbox, S3, or SFTP. |
| `rclone listremotes` | List all configured remote storage connections. |
| `rclone ls remote:/path` | List files and their sizes in remote storage. |
| `rclone copy [source] [destination]` | Copy files between local and remote storage without deleting extra destination files. |
| `rclone sync [source] [destination]` | Synchronize the destination with the source, deleting extra destination files if necessary. |
| `rclone move [source] [destination]` | Move files between local and remote storage. |
| `rclone mount remote:/path /local/mountpoint --vfs-cache-mode writes` | Mount remote storage as a local filesystem with write caching enabled. |
| `rclone check [source] [destination]` | Verify that files at the source and destination match. | 

* `fusermount -z` or `umount -l` is for lazy unmounting. This allows you to move on without waiting for the system to resolve the issue.

#### User Management

| Command                          | Description                                                                 |
|----------------------------------|-----------------------------------------------------------------------------|
| `adduser [username]`             | Create a new user.                                                          |
| `passwd [username]`              | Change the password for a user.                                             |
| `deluser [username]`             | Delete a user.                                                              |
| `usermod -aG [group] [username]` | Add a user to a group.                                                      |

#### System Information

| Command                          | Description                                                                 |
|----------------------------------|-----------------------------------------------------------------------------|
| `uname -a`                       | Display all system information.                                             |
| `uname -r`                       | Display the kernel version.                                                 |
| `uptime`                         | Show how long the system has been running.                                  |
| `date`                           | Display or set the system date and time.                                    |
| `who`                            | Show who is logged into the system.                                         |
| `whoami`                         | Display the current logged-in user's username.                              |
| `systemd-analyze`                | Analyze system boot performance and startup times.                          |

#### Package Management (Debian-based systems)

| Command                          | Description                                                                 |
|----------------------------------|-----------------------------------------------------------------------------|
| `apt update`                     | Update the package index.                                                   |
| `apt upgrade`                    | Upgrade all installed packages to their latest versions.                    |
| `apt install [package]`          | Install a new package.                                                      |
| `apt remove [package]`           | Remove an installed package.                                                |
| `apt purge [package]`            | Remove an installed package completely.                                     |
| `apt search [package]`           | Search for a package in the repositories.                                   |
| `snap install [package]`         | Install a new package.                                                      |
| `snap remove [package]` <br> `rm -rf ~/snap/[package]` | Remove an installed package completely, including its leftover data. |

Note: `apt` and `snap` should be run with `sudo`, e.g., `sudo apt purge cloudcompare`.

#### Text Processing

| Command                          | Description                                                                 |
|----------------------------------|-----------------------------------------------------------------------------|
| `grep [pattern] [file]`          | Search for a pattern in a file.                                             |
| `grep -RInE [pattern] [path]`    | Recursive search (`-R`), ignore binaries (`-I`), line numbers (`-n`), regex (`-E`). |
| `grep -o [pattern] [file]`       | Print only matching text.                                                   |
| `grep -i [pattern] [file]`       | Case-insensitive search.                                                    |
| `grep -v [pattern] [file]`       | Show lines that do not match.                                               |
| `grep -l [pattern] [path]`       | Show filenames containing matches.                                          |
| `grep -C 3 [pattern] [file]`     | Show 3 lines before and after each match (`-A` after, `-B` before).         |
| `rg [pattern] [path]`            | Fast recursive search. Install with `sudo apt install ripgrep`.             |
| `sed 's/[old]/[new]/' [file]`    | Replace text using stream editor.                                           |
| `awk '{print $1}' [file]`        | Print the first whitespace-separated field.                                 |

#### Compression and Archiving

| Command                          | Description                                                                 |
|----------------------------------|-----------------------------------------------------------------------------|
| `tar -cvf [archive.tar] [files]` | Create a tarball archive of files.                                          |
| `tar -xvf [archive.tar]`         | Extract files from a tarball archive.                                       |
| `gzip [file]`                    | Compress a file using gzip.                                                 |
| `gunzip [file.gz]`               | Decompress a gzip compressed file.                                          |


This cheat sheet provides a quick reference to common Linux commands. For more detailed information, refer to the manual pages by typing `command --help` or `man command` in the terminal. 


## Examples

```bash
# Copy a local file(s) to a remote host:
# -r: copy directories recursively.
scp -r /path/to/local/file.txt user@remote_host:/path/to/remote/directory/

# Copy a file from a remote host to the local machine:
scp user@remote_host:/path/to/remote/file.txt /path/to/local/directory/

# Synchronize a local directory to a remote host:
# `-a`: Archive mode (preserves permissions, times, symbolic links, etc.).
# `-v`: Verbose output.
# `-z`: Compress data during transfer. Slow option.
# `-P`: shows progress and allows resume with the same command if interrupted
rsync -avP /path/to/local/directory/ user@remote_host:/path/to/remote/directory/

# Synchronize a remote directory to the local machine:
rsync -avP user@remote_host:/path/to/remote/directory/ /path/to/local/directory/

# Mounts a USB drive at /mnt/usb so you can access its files.
mount /dev/sdb1 /mnt/usb
# To unmount the filesystem mounted with:
umount /dev/sdb1
# or
umount /mnt/usb
# If the device is busy and won't unmount, try:
umount -l /mnt/usb  # Lazy unmount

# Find the process ID(s) of a running program:
# pgrep -ifa porcesss_name: -i: ingore case, -f only process id, -a: full command, similar to ps aux | grep process name
pgrep process_name

# Find processes by user:
pgrep -u username

# Find patterns with line numbers
rg -n "detach|__main__" # n: line number (default), e: regular expression (works without n, e in this example)
grep -RInE 'detach|__main__' . # n: line number, E: regular expression, R: recursive, I: ingore binaries

# Some grep examples: both returns:
# 243348,"2025-05-01 00:02:30","2025-05-01","00:02:30","GPS",7,4143,99,0,1.2,51.966053,4.091862,86,0,195,31,-284,-200,-183,492,228,912,NA,0.46459379209882,0.215299562192136,0.861198248768544,1.00192999596723
grep -E '"GPS",([0-9]+,){4}[0-9]+(\.[0-9]+)?,51.966053,4.091862' all_devices_calibrated.csv
grep -E "\"GPS\",.*51.966053,4.091862" all_devices_calibrated.csv

# Find differences
diff --color -U 0 file1 file2
diff <(awk 'NR>1 {print $1}' results_fixed.csv) <(awk 'NR>1 {print $1}' results.csv)

# Print only lines 1000 through 397180 from data.csv and save them to data_1000_397180.csv
sed -n '1000,397180p' data.csv > data_1000_397180.csv

# Display the absolute path
readlink -f $HOME

# To create a symbolic link named `my_link` that points to a file `myfile.txt`
ln -s myfile.txt my_link

# To unzip a file to a specific location
unzip filename.zip -d /path/to/destination

# Save both standard output and error to a file. The output is also displayed on the screen.
# tee: Copy standard input to each FILE, and also to standard output.
# 2>&1: redirects stderr (2) to stdout (1).
your_command > output.txt 2>&1
your_command 2>&1 | tee output.txt

# Convert png to pdf by ImageMagick
sudo apt install imagemagick
# ImageMagick has a security policy that restricts writing PDFs. You can fix this by modifying the ImageMagick policy file and then convert your file.
# Open the policy file for editing:
sudo nano /etc/ImageMagick-6/policy.xml
# Find and modify the PDF policy:
# change `<policy domain="coder" rights="none" pattern="PDF" />` to `<policy domain="coder" rights="read | write" pattern="PDF" />` 
# Convert the png to pdf 
convert your_image.png -density 300 your_image.pdf

# Copy many small files
tar -cf archive.tar /path/to/source
split -b 2000M archive.tar archive.tar.part. # FAT32 max 4GB
# rsync -ah --info=progress2 archive.tar /media/your_usb/ # or just copy
tar -xf archive.tar

# Shows saved wired connection settings, including 802.1X config.
nmcli connection show 'Wired connection 1'
# Reconnects wired networking so new security settings apply.
nmcli connection down 'Wired connection 1'
nmcli connection up 'Wired connection 1'
# Shows whether traffic is going through wired or Wi-Fi.
ip route
# Shows whether Ethernet is connected, unavailable, or disconnected. Show ethernet-interface names to be used in command such as `nmcli device show <ethernet-interface>, e.g. enp134s0
nmcli device status
# Shows wired IP address, gateway, DNS, and carrier state.
nmcli device show <ethernet-interface> # nmcli device show enp134s0
# Shows physical link status, speed, duplex, and whether the cable/port has carrier.
ethtool <ethernet-interface> # ethtool enp134s0
```

## Courses

From [Software Carpentry](https://software-carpentry.org/lessons), follow "The Unix Shell" course.