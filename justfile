go:
    git add .
    git commit -m "dev"
    git push --force-with-lease
lfg:
    just go
    ssh serveradmin@drone 'cd /opt/onboard-cpu && source .venv/bin/activate && ./scripts/run_transmitter.sh --target-host 192.168.178.31 --target-port 8765 --protocol tcp --video-port 5000 --fps 60 --width 640 --height 480 --encoding h264'

save-from-local:
    rsync -aP --info=progress2 --ignore-existing -e ssh serveradmin@192.168.178.239:~/captures/ /root/drone/captures
    cp -r /root/drone/captures /mnt/smb/caputures/

