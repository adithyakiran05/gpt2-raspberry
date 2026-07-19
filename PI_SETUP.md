# Running on a Fresh Raspberry Pi Zero W

If you are starting with a brand-new, freshly flashed Raspberry Pi Zero W (running Raspberry Pi OS Lite), follow these detailed instructions to get the 4-bit GPT-2 inference engine running.

## 1. Connect and Update the Pi

First, SSH into your Raspberry Pi from your Windows machine:
```bash
ssh pi@<your_pi_ip_address>
```

Once logged in, it's highly recommended to update the package lists to ensure you get the latest compiler versions:
```bash
sudo apt update
sudo apt upgrade -y
```

## 2. Install the C++ Compiler

Our inference engine is written in pure C++, meaning we don't need any bulky Python libraries or PyTorch installed on the Pi! We only need the GNU C++ compiler (`g++`).

Install the essential build tools:
```bash
sudo apt install build-essential -y
```
*(You can verify it installed correctly by running `g++ --version`)*

## 3. Transfer the Files

You need to transfer three specific files from your Windows machine to the Raspberry Pi:
1. `inference.cpp` (The C++ source code)
2. `gpt2_4b.bin` (The ~191MB bit-packed quantized model weights)
3. `vocab.txt` (The tokenizer vocabulary)

Open a **new** PowerShell window on your Windows machine (do not do this inside the SSH session) and use `scp` to copy the files over to the Pi's home directory:

```bash
cd D:\onebit
scp inference.cpp gpt2_4b.bin vocab.txt pi@<your_pi_ip_address>:~/ 
```
*(This will take a few minutes as transferring 191MB over the Pi Zero W's Wi-Fi chip is a bit slow).*

## 4. Compile the Engine

Switch back to your SSH session on the Raspberry Pi. You should now see the three files in your home directory if you run `ls`.

Compile the `inference.cpp` file. We will use maximum optimization (`-O3`) and flags specifically tailored to the Pi Zero W's ARMv6 architecture to squeeze out every drop of performance:

```bash
g++ -O3 -mcpu=arm1176jzf-s -mfpu=vfp -mfloat-abi=hard inference.cpp -o gpt2_inference
```

## 5. Run the Model!

Once the compilation finishes (it will take a few seconds), you will have an executable file named `gpt2_inference`. 

Execute it:
```bash
./gpt2_inference
```

The engine will instantly map the 191MB binary into memory and begin generating text token by token!

> **Note on Speed:** The Raspberry Pi Zero W is powered by a 1 GHz single-core ARMv6 CPU. Even with 4-bit packing and zero dependencies, calculating millions of parameters per token will take several seconds per word. Be patient and watch it work its magic!
